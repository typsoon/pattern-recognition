"""Immutable starter Hungarian matching and DETR loss for Task 7.

DO NOT MODIFY this file. Personas modifying matching or losses should implement
their own loss/matcher in their persona file and pass `loss_fn=...` to `train_detr`.
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou

from common import C, corners, device


@torch.no_grad()
def match(logits, boxes, targets, w_class=1., w_l1=5., w_giou=2.):
    # logits, boxes - the outputs of one decoder layer; targets - a list of (labels, boxes), one per image
    # returns: three index tensors (image, query, object): in image `image`, query `query` is paired with object `object`,
    #          where `object` indexes the batch's objects concatenated image after image
    labels, true_boxes = torch.cat([t[0] for t in targets]), torch.cat([t[1] for t in targets])
    probs, pred_boxes = logits.float().flatten(0, 1).softmax(-1), boxes.float().flatten(0, 1)
    cost = (
        -w_class * probs[:, labels]
        + w_l1 * torch.cdist(pred_boxes, true_boxes, p=1)
        - w_giou * generalized_box_iou(corners(pred_boxes), corners(true_boxes))
    )  # every query vs every object of the batch
    cost = cost.view(*logits.shape[:2], -1).cpu()
    image_idx, query_idx, object_idx, first = [], [], [], 0
    for i, image_cost in enumerate(cost.split([len(t[0]) for t in targets], -1)):
        query, obj = linear_sum_assignment(image_cost[i].numpy())    # image i's queries vs image i's objects
        image_idx.append(torch.full((len(query),), i))
        query_idx.append(torch.as_tensor(query))
        object_idx.append(torch.as_tensor(obj) + first)
        first += image_cost.shape[-1]
    return [torch.cat(x).to(device) for x in (image_idx, query_idx, object_idx)]


def detr_loss(outputs, targets, no_object_weight=.1, w_l1=5., w_giou=2.):
    # outputs - the model's list of (logits, boxes), one pair per decoder layer; targets - a list of (labels, boxes), one per image
    # returns: the paper's Hungarian loss (Eq. 2), added up over the decoder layers
    labels, true_boxes = torch.cat([t[0] for t in targets]), torch.cat([t[1] for t in targets])
    class_weight = torch.ones(C + 1, device=device)
    class_weight[C] = no_object_weight
    loss = 0
    for logits, boxes in outputs:
        logits, boxes = logits.float(), boxes.float()
        image, query, obj = match(logits, boxes, targets)
        target_class = torch.full(logits.shape[:2], C, device=device)   # every query should say "no object" ...
        target_class[image, query] = labels[obj]                         # ... except the matched ones
        matched, true = boxes[image, query], true_boxes[obj]
        loss = loss + (
            F.cross_entropy(logits.flatten(0, 1), target_class.flatten(), class_weight)
            + w_l1 * (matched - true).abs().sum() / len(labels)
            + w_giou * (1 - generalized_box_iou(corners(matched), corners(true)).diag()).sum() / len(labels)
        )
    return loss

