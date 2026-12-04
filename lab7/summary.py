"""CPU-safe summary table and cross-variant comparison plot for Task 7.

Run directly via `%run summary.py` (or locally with `--no-drive-mount --output-dir <dir>`).
Reads all `{variant}_seed{seed}.json` files in `output_dir`, prints mean ± SD
against the baseline, and saves/displays `figures/all_variants_comparison.png`.
"""

from __future__ import annotations

import argparse

from experiment_utils import (
    add_output_arguments,
    load_all_summaries,
    order_variants,
    prepare_output_dir,
    summarize_seeds,
)
from plots import plot_all_variants_comparison


def _format_summary_row(variant: str, variant_stats: dict, baseline_stats: dict | None) -> str:
    """Format one variant's aggregated multi-seed metrics as a fixed-width table row."""
    sc_map_mean, sc_map_std = variant_stats["scattered_mAP"]
    sc_nms_map = variant_stats["scattered_mAP_nms07"][0]
    fl_map_mean, fl_map_std = variant_stats["flock_mAP"]
    fl_nms_map = variant_stats["flock_mAP_nms07"][0]
    sc_dup_rate = variant_stats["scattered_dup_rate"][0]
    fl_dup_rate = variant_stats["flock_dup_rate"][0]

    delta = ""
    if baseline_stats is not None and variant != "baseline":
        delta = (
            f"  [Δ sc {sc_map_mean - baseline_stats['scattered_mAP'][0]:+.1f}, "
            f"fl {fl_map_mean - baseline_stats['flock_mAP'][0]:+.1f}]"
        )

    return (
        f"{variant:<24} {variant_stats['n_seeds']:>2} | "
        f"{sc_map_mean:5.1f} ± {sc_map_std:4.1f}   {sc_nms_map:6.1f} {sc_nms_map - sc_map_mean:+5.1f} | "
        f"{fl_map_mean:5.1f} ± {fl_map_std:4.1f}   {fl_nms_map:6.1f} {fl_nms_map - fl_map_mean:+5.1f} | "
        f"   {sc_dup_rate:.3f} / {fl_dup_rate:.3f}{delta}"
    )


def main(argv: list | None = None) -> None:
    """Load saved JSON summaries, print multi-seed comparison table, and plot variant chart."""
    parser = argparse.ArgumentParser(description="Summarize all Task 7 variants from saved JSONs.")
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    grouped = load_all_summaries(output_dir)
    if not grouped:
        print(f"No '*_seed*.json' summaries found in {output_dir}.")
        return

    ordered = order_variants(grouped)
    stats_by_variant = {variant_name: summarize_seeds(grouped[variant_name]) for variant_name in ordered}
    baseline_stats = stats_by_variant.get("baseline")

    header = (
        f"{'Variant':<24} {'n':>2} | {'Scattered mAP':>14} {'+NMS':>6} {'Gap':>5} | "
        f"{'Flock mAP':>14} {'+NMS':>6} {'Gap':>5} | {'Dup@0.3 (Sc / Fl)':>17}"
    )
    print("=" * len(header))
    print("TASK 7 — MULTI-SEED RESULTS SUMMARY (mAP@0.5 in %)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for variant_name in ordered:
        print(_format_summary_row(variant_name, stats_by_variant[variant_name], baseline_stats))
    print("=" * len(header))

    fig_path = output_dir / "figures" / "all_variants_comparison.png"
    plot_all_variants_comparison(grouped, save_path=fig_path)
    print(f"Saved comparison figure to {fig_path}")


if __name__ == "__main__":
    main()

