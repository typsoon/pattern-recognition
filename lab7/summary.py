"""CPU-safe summary table and cross-variant comparison plot for Task 7.

Run directly via `%run summary.py` (or locally with `--no-drive-mount --output-dir <dir>`).
Reads all `{variant}_seed{seed}.json` files in `output_dir`, prints mean ± SD
against the baseline, and saves/displays `figures/all_variants_comparison.png`.
"""

import argparse

from experiment_utils import (
    add_output_arguments,
    load_all_summaries,
    prepare_output_dir,
    summarize_seeds,
    tee_logs,
)
from plots import plot_all_variants_comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize all Task 7 variants from saved JSONs.")
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / "summary.log"):
        grouped = load_all_summaries(output_dir)
        if not grouped:
            print(f"No '*_seed*.json' summaries found in {output_dir}.")
            return

        ordered = (["baseline"] if "baseline" in grouped else []) + [
            k for k in sorted(grouped) if k != "baseline"
        ]
        aggs = {k: summarize_seeds(grouped[k]) for k in ordered}
        base = aggs.get("baseline")

        header = (
            f"{'Variant':<24} {'n':>2} | {'Scattered mAP':>14} {'+NMS':>6} {'Gap':>5} | "
            f"{'Flock mAP':>14} {'+NMS':>6} {'Gap':>5} | {'Dup@0.3 (Sc / Fl)':>17}"
        )
        print("=" * len(header))
        print("TASK 7 — MULTI-SEED RESULTS SUMMARY (mAP@0.5 in %)")
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        for k in ordered:
            a = aggs[k]
            sm, ss = a["scattered_mAP"]
            sn = a["scattered_mAP_nms07"][0]
            fm, fs = a["flock_mAP"]
            fn = a["flock_mAP_nms07"][0]
            ds = a["scattered_dup_rate"][0]
            df = a["flock_dup_rate"][0]
            delta = ""
            if base is not None and k != "baseline":
                delta = f"  [Δ sc {sm - base['scattered_mAP'][0]:+.1f}, fl {fm - base['flock_mAP'][0]:+.1f}]"
            print(
                f"{k:<24} {a['n_seeds']:>2} | "
                f"{sm:5.1f} ± {ss:4.1f}   {sn:6.1f} {sn - sm:+5.1f} | "
                f"{fm:5.1f} ± {fs:4.1f}   {fn:6.1f} {fn - fm:+5.1f} | "
                f"   {ds:.3f} / {df:.3f}{delta}"
            )
        print("=" * len(header))

        fig_path = output_dir / "figures" / "all_variants_comparison.png"
        plot_all_variants_comparison(grouped, save_path=fig_path)
        print(f"Saved comparison figure to {fig_path}")


if __name__ == "__main__":
    main()

