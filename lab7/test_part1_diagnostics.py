"""CPU regression checks; a device/data shim bypasses only common.py's CUDA guard.

Run from lab7: python -m unittest -v test_part1_diagnostics
The real starter network, Hungarian matcher and evaluation functions are used.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import dn_diagnostics as diagnostics
import torch
from torchvision.ops import box_convert

LAB_DIR = Path(__file__).resolve().parent
# Staged tests can use the untouched repo dependencies while implementation is prepared in /tmp.
if not (LAB_DIR / "network.py").is_file():
    network_spec = importlib.util.find_spec('network')
    assert network_spec is not None and network_spec.origin is not None
    LAB_DIR = Path(network_spec.origin).parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def cpu_starter():
    common = types.ModuleType("common")
    common.__dict__.update(C=3, SIZE=128, device="cpu",
        corners=lambda boxes: box_convert(boxes, "cxcywh", "xyxy"),
        load_datasets=lambda: (_ for _ in ()).throw(AssertionError("Unexpected dataset access")))
    with patch.dict(sys.modules, {"common": common}):
        network = load_module("part1_cpu_network", LAB_DIR / "network.py")
        loss = load_module("part1_cpu_loss", LAB_DIR / "loss.py")
        with patch.dict(sys.modules, {"network": network, "loss": loss}):
            yield common, network


def scene_batch(n=2):
    images = torch.zeros(n, 3, 128, 128, dtype=torch.uint8)
    objects = [(torch.tensor([[32., 32., 96., 96.]]), torch.tensor([0])) for _ in range(n)]
    targets = [(torch.tensor([0]), torch.tensor([[.5, .5, .5, .5]])) for _ in range(n)]
    return images, objects, targets


def constant_detector(network):
    model = network.TinyDETR(d=16, n_queries=4, n_encoder=1, n_decoder=2, heads=2, dropout=0)
    with torch.no_grad():
        model.class_head.weight.zero_()
        model.class_head.bias.copy_(torch.tensor([3., 0., 0., 0.]))
        model.box_head[-1].weight.zero_()
        model.box_head[-1].bias.zero_()
    return model


class Part1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_query_identity_pair_counts_and_empty_detections(self):
        logits = torch.tensor([[[10., 0., 0., -1.], [9., 0., 0., -1.],
                                [8., 0., 0., -1.], [0., 0., 0., 10.]]])
        boxes = torch.tensor([[[.5,.5,.5,.5], [.5,.5,.5,.5], [.1,.1,.1,.1], [.5,.5,.5,.5]]])
        _, objects, _ = scene_batch(1)
        result = diagnostics.query_diagnostics(logits, boxes, objects)
        self.assertEqual(result['queries'][0]['primary'], 1)
        self.assertEqual(result['queries'][1]['duplicate'], 1)
        self.assertEqual(result['queries'][2]['false_positive'], 1)
        self.assertEqual(result['queries'][3]['below_threshold'], 1)
        self.assertEqual(result['cofire_matrix'][0][1], 1)
        self.assertEqual(result['pairs'][0]['same_object_fraction_when_both_active'], 1)
        empty = diagnostics.query_diagnostics(logits, boxes, objects, min_score=1)
        self.assertTrue(all(q['below_threshold'] == 1 for q in empty['queries']))
        self.assertTrue(all(p['same_object_images'] == 0 for p in empty['pairs']))

    def test_assignment_flips_and_sparse_matrix(self):
        class Detector(torch.nn.Module):
            swapped = False
            def forward(self, images):
                boxes = torch.tensor([[[.2,.2,.1,.1],[.8,.8,.1,.1]]])
                if self.swapped:
                    boxes = boxes.flip(1)
                logits = torch.tensor([[[3.,0.,0.,0.],[3.,0.,0.,0.]]])
                return [(logits, boxes)]
        targets = [(torch.tensor([0,0]), torch.tensor([[.2,.2,.1,.1],[.8,.8,.1,.1]]))]
        with cpu_starter(), tempfile.TemporaryDirectory() as tmp:
            tracker = diagnostics.AssignmentTracker(torch.zeros(1,3,128,128), targets, path=Path(tmp)/'trace.json')
            model = Detector().train()
            state = torch.get_rng_state()
            first = tracker(1,model,{})
            self.assertNotIn('assignment_flip_rate',first)
            model.swapped = True
            self.assertEqual(tracker(2,model,{})['assignment_flip_rate'],1)
            self.assertEqual(tracker(3,model,{})['assignment_flip_rate'],0)
            self.assertTrue(model.training)
            torch.testing.assert_close(torch.get_rng_state(),state)
            trace = json.loads((Path(tmp)/'trace.json').read_text())
            self.assertEqual(trace['records'][1]['query_for_object'],[1,0])
            self.assertCountEqual(trace['records'][1]['sparse_assignment'],[[0,1,0],[0,0,1]])
            self.assertNotIn('assignment_flip_rate',tracker(1,Detector(),{}))

    def test_background_gradients_and_no_parameter_mutation(self):
        with cpu_starter() as (_,network):
            model = constant_detector(network).train()
            images,objects,targets = scene_batch()
            before = {k:v.clone() for k,v in model.state_dict().items()}
            parameter = next(model.parameters())
            parameter.grad = torch.ones_like(parameter)
            grad_before = parameter.grad.clone()
            result = diagnostics.gradient_diagnostics(model,images,targets,objects)
            self.assertAlmostEqual(result['background_gradient_ratio_sum_reduction'],.1,places=5)
            self.assertAlmostEqual(result['background_gradient_ratio_mean_reduction'],.1*4/(1+.1*3),places=5)
            self.assertEqual(result['groups']['unmatched']['mean_box_gradient_norm'],0)
            self.assertEqual(result['groups']['unmatched_duplicates']['count'],6)
            self.assertTrue(model.training)
            for k,v in before.items():
                torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
            torch.testing.assert_close(grad_before,parameter.grad)
            strong = diagnostics.gradient_diagnostics(model,images,targets,objects,no_object_weight=1)
            self.assertAlmostEqual(strong['background_gradient_ratio_mean_reduction'],1,places=5)

    def test_attention_layer_metrics_plots_and_report(self):
        with cpu_starter() as (_,network), tempfile.TemporaryDirectory() as tmp:
            model = constant_detector(network).train()
            images,objects,targets = scene_batch()
            state = {k:v.clone() for k,v in model.state_dict().items()}
            attention,weights = diagnostics.attention_diagnostics(model,images,objects)
            self.assertEqual(len(attention),2)
            self.assertEqual(attention[0]['duplicate_pairs'],12)
            self.assertEqual(weights['layer1_cross'].shape,(2,4,256))
            for weight in weights.values():
                torch.testing.assert_close(weight.sum(-1),torch.ones_like(weight.sum(-1)))
            self.assertTrue(model.training)
            raw = diagnostics.raw_predictions(model,images,batch_size=1)
            self.assertEqual(raw[-1][1].shape,(2,4,4))
            layers = diagnostics.layer_diagnostics(model,{'scattered':(images,objects),'flock':(images,objects)})
            self.assertEqual(layers['scattered'][0]['mAP'],23.3)
            self.assertEqual(layers['flock'][1]['duplicates_per_object'],3)
            result = {'config':{}, 'evaluate':{'scattered':23.3,'flock':23.3},
                      'query_analysis':diagnostics.query_diagnostics(*raw[-1],objects), 'layers':layers,
                      'attention':attention,'gradients':diagnostics.gradient_diagnostics(model,images,targets,objects),
                      'geometry':{'scattered':diagnostics.scene_geometry(objects)}}
            paths = diagnostics.plot_diagnostics(result,[],tmp)
            self.assertEqual(len(paths),4)
            self.assertTrue(all(Path(p).is_file() for p in paths))
            diagnostics.write_report(result,[],Path(tmp)/'report.md')
            self.assertIn('Epoch trace unavailable',(Path(tmp)/'report.md').read_text())
            # Diagnostic forwards do not update BN statistics or parameters.
            for k,v in state.items():
                torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)

    def test_instrumentation_preserves_real_training(self):
        with cpu_starter() as (_, network), tempfile.TemporaryDirectory() as tmp:
            import training
            images, objects, targets = scene_batch()
            tracker = diagnostics.AssignmentTracker(images, targets, objects=objects,
                                                    path=Path(tmp)/'trace.json', gradient_images=2)
            train = partial(training.train_detr, train_images=images, train_targets=targets,
                            model_fn=lambda: constant_detector(network),
                            epochs=2, seed=3, batch_size=1, log_every=2)
            plain = train()
            instrumented = train(on_epoch_end=tracker)
            for key, value in plain['model'].state_dict().items():
                torch.testing.assert_close(value, instrumented['model'].state_dict()[key], rtol=0, atol=0)
            self.assertEqual([r['loss'] for r in plain['history']], [r['loss'] for r in instrumented['history']])
            self.assertEqual(len(tracker.records), 2)
            self.assertIn('gradients', tracker.records[0])

    def test_control_specs_keep_dn_within_part2_budget(self):
        args = Namespace(epochs=30, long_epochs=90, decoder_depths=[3,6],
                         background_weights=[.1,1.], compare_dn_weight=.05)
        specs = diagnostics._experiment_specs(args)
        self.assertEqual(len(specs), 9)
        dn_specs = [s for s in specs if s['dn_weight'] is not None]
        self.assertEqual(len(dn_specs), 1)
        self.assertEqual(dn_specs[0]['epochs'], 30)

    def test_shared_runner_paths_caching_and_checkpoint_only_analysis(self):
        with cpu_starter() as (common,network), tempfile.TemporaryDirectory() as tmp:
            images,objects,targets = scene_batch()
            datasets=lambda:(images,objects,targets,{'scattered':(images,objects),'flock':(images,objects)})
            common.__dict__.update(load_datasets=datasets,
                to_targets=lambda _: targets, make_set=lambda *_args,**_kwargs:(images,objects))
            original_network=types.SimpleNamespace(TinyDETR=network.TinyDETR)
            factory=lambda **kwargs: constant_detector(original_network)
            import runner

            import checkpointing
            calls=[]
            def fake_train(**kwargs):
                calls.append(kwargs)
                self.assertIs(kwargs['train_images'],images)
                model=kwargs['model_fn']()
                for epoch in range(1,kwargs['epochs']+1):
                    kwargs['on_epoch_end'](epoch,model,{})
                return {'model':model,'history':[{'epoch':1,'loss':1.,'elapsed_sec':0.,'lr':.001}],
                        'epochs':kwargs['epochs'],'train_time_sec':0.,'seed':kwargs['seed']}
            argv=['--no-drive-mount','--output-dir',tmp,'--epochs','2',
                  '--seeds','0','1','--probe-size','2','--gradient-images','2']
            with patch.object(network,'TinyDETR',factory), patch.object(runner,'train_detr',fake_train), \
                    patch.object(runner,'load_datasets',datasets), patch.object(runner,'plot_method_report',return_value=[]):
                diagnostics.main(argv)
                self.assertEqual(len(calls),2)
                variant='part1_baseline_e2_depth3_bg0.1'
                for seed in (0,1):
                    paths=checkpointing.checkpoint_paths(tmp,variant,seed)
                    self.assertTrue(all(path.is_file() for path in paths.values()))
                    self.assertTrue((Path(tmp)/f'{variant}_assignments_seed{seed}.json').is_file())
                    report=json.loads((Path(tmp)/f'part1_{variant}_seed{seed}_diagnostics.json').read_text())
                    self.assertEqual(report['evaluate'],{'scattered':23.3,'flock':23.3})
                    self.assertEqual(len(report['layers']['scattered']),2)
                self.assertTrue((Path(tmp)/'results.csv').is_file())
                self.assertFalse((Path(tmp)/'part1').exists())
                diagnostics.main(argv)
                self.assertEqual(len(calls),2)  # Standard train_or_load cache is reused.
                checkpointing.save_checkpoint(Path(tmp)/'checkpoints'/'baseline_seed0.pt',factory(),variant='baseline',seed=0,extra={'epochs':30})
                diagnostics.main(['--no-drive-mount','--output-dir',tmp,'--analysis-only','--seeds','0',
                                  '--probe-size','2','--gradient-images','2'])
                self.assertEqual(len(calls),2)
                report=json.loads((Path(tmp)/'part1_baseline_seed0_diagnostics.json').read_text())
                self.assertEqual(report['config']['epochs'],30)
                self.assertIsNone(report['assignment_trace_file'])

    def test_existing_b_and_c_entrypoints_keep_runner_contract(self):
        with cpu_starter():
            import runner
            contract=inspect.signature(runner.run_variant_experiment)
            fake_runner=types.ModuleType('runner')
            calls=[]
            fake_runner.__dict__['run_variant_experiment']=lambda **kwargs:calls.append(kwargs)
            with patch.dict(sys.modules,{'runner':fake_runner}):
                b=load_module('part1_cpu_b',LAB_DIR/'patch_b_iou_loss.py')
                c=load_module('part1_cpu_c',LAB_DIR/'patch_c_spatial_refine.py')
                b.main(['--seeds','0'])
                c.main(['--seeds','0'])
            self.assertEqual([call['variant'] for call in calls],['patch_b_iou_loss','patch_c_spatial_refine'])
            for call in calls:
                contract.bind(**call)
                self.assertIn('post_run_fn',call)

    def test_baseline_records_part1_traces_through_shared_factory(self):
        with cpu_starter():
            fake_runner=types.ModuleType('runner')
            calls=[]
            fake_runner.__dict__.update(run_variant_experiment=lambda **kwargs:calls.append(kwargs),
                                        load_baseline_detections=lambda *_args,**_kwargs:None)
            with patch.dict(sys.modules,{'runner':fake_runner}):
                baseline=load_module('part1_cpu_baseline',Path(diagnostics.__file__).parent/'baseline.py')
                baseline.main(['--seeds','0'])
            self.assertEqual(calls[0]['variant'],'baseline')
            self.assertEqual(calls[0]['on_epoch_end_factory'].keywords['variant'],'baseline')
            self.assertTrue(calls[0]['is_baseline'])

    def test_summary_loader_excludes_b_c_and_a_diagnostic_json(self):
        from experiment_utils import atomic_json_save, load_all_summaries
        with tempfile.TemporaryDirectory() as tmp:
            for method in ('patch_a_dn','patch_b_iou_loss','patch_c_spatial_refine'):
                atomic_json_save(Path(tmp)/f'{method}_seed0.json',{'variant':method,'seed':0})
                for suffix in ('calibration','anchor_diagnostics','dn_diagnostics','assignments'):
                    atomic_json_save(Path(tmp)/f'{method}_{suffix}_seed0.json',{'variant':method,'seed':0})
            grouped=load_all_summaries(tmp)
            self.assertEqual(len(grouped),3)
            self.assertTrue(all(len(rows)==1 for rows in grouped.values()))

    def test_task_a_post_run_and_cli_use_shared_hooks(self):
        with cpu_starter() as (_,network), tempfile.TemporaryDirectory() as tmp:
            dn=load_module('part1_cpu_dn', Path(diagnostics.__file__).parent/'patch_a_dn.py')
            fake_runner=types.ModuleType('runner')
            calls=[]
            fake_runner.__dict__['run_variant_experiment']=lambda **kwargs:calls.append(kwargs)
            with patch.dict(sys.modules,{'runner':fake_runner}):
                for weight in (0.,.1,1.):
                    dn.main(['--dn-weight',str(weight),'--no-drive-mount','--output-dir',tmp])
                    self.assertIn('on_epoch_end_factory',calls[-1])
                    self.assertIn('post_run_fn',calls[-1])
                    self.assertEqual(calls[-1]['loss_fn'].keywords['dn_weight'],weight)
                    self.assertEqual(calls[-1]['forward_fn'] is None,weight==0)
            import checkpointing
            factory=lambda:constant_detector(network)
            variant='patch_a_dn_weight0.05'
            probe,_,targets=scene_batch(32)
            for method in (variant,'baseline'):
                model=factory()
                checkpointing.save_checkpoint(checkpointing.checkpoint_paths(tmp,method,0)['ckpt'],
                                              model,variant=method,seed=0,extra={'epochs':2})
                tracker=diagnostics.AssignmentTracker(probe,targets,path=diagnostics.assignment_path(tmp,method,0))
                tracker(1,model,{})
                tracker(2,model,{})
            images,objects,_=scene_batch()
            with patch.object(dn,'TinyDETR',factory):
                payload=dn.run_dn_diagnostics(tmp,variant=variant,model_fn=factory,
                    test_sets={'scattered':(images,objects),'flock':(images,objects)},show=False)
            self.assertEqual(set(payload['methods']),{variant,'baseline'})
            self.assertEqual(payload['methods'][variant]['assignment_curve'][-1]['flip_rate'],0.)
            self.assertTrue((Path(tmp)/f'{variant}_dn_diagnostics_seed0.json').is_file())
            self.assertTrue((Path(tmp)/'figures'/f'{variant}_dn_diagnostics_seed0.png').is_file())


if __name__ == '__main__':
    unittest.main()
