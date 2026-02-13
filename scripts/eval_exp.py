import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# --- Configuration ---
BASE_DIR = Path(".")
LRS = [0.0001]
PERCENTILES = [10]
DIMS = [1, 2, 3]
POLICY_SIZES = ["small", "medium", "large"]
DATASET_SIZES = [10000, 50000, 100000]
SELECTED_POLICIES_DIR = Path("selected_policies")
MIN_SEED, MAX_SEED = 0, 27


def safe_divide(numerator: float, denominator: float) -> float:
    """Performs division, handling the case where the denominator is zero."""
    if denominator == 0:
        return float("inf") if numerator != 0 else 1.0
    return numerator / denominator


def parse_run_name(run_name: str) -> dict[str, Any] | None:
    """Parses policy size and dataset size from a directory name."""
    pattern = re.compile(
        r".*_({policy_sizes})_({dataset_sizes})_seed_(\d+)".format(
            policy_sizes="|".join(POLICY_SIZES),
            dataset_sizes="|".join(map(str, DATASET_SIZES)),
        )
    )
    match = pattern.match(run_name)
    if match:
        return {
            "policy_size": match.group(1),
            "dataset_size": int(match.group(2)),
            "seed": int(match.group(3)),
        }
    return None


def analyze_experiments() -> None:
    """
    Traverses experiment directories, compares latent grid stats to a baseline,
    and reports on range coverage and detailed collapse statistics.
    """
    for percentile in PERCENTILES:
        for lr in LRS:
            for dim in DIMS:
                exp_name = f"trained_autoencoders_keep_{percentile}p_lr_{lr}_dim_{dim}"
                exp_path = BASE_DIR / exp_name

                if not exp_path.is_dir():
                    continue

                print(f"\n{'=' * 80}")
                print(f"ANALYZING: Percentile={percentile}, LR={lr}, Dim={dim}")
                print(f"{'=' * 80}")

                collapsed_runs: list[str] = []
                collapsed_policy_counts = defaultdict(int)
                collapsed_dataset_counts = defaultdict(int)

                agg_stats = defaultdict(
                    lambda: defaultdict(lambda: {"latent": [], "selected": []})
                )
                run_counts = defaultdict(lambda: {"latent": 0, "selected": 0})

                run_dirs = [d for d in exp_path.iterdir() if d.is_dir()]
                num_runs = len(run_dirs)
                for run_dir in run_dirs:
                    params = parse_run_name(run_dir.name)
                    if not (params and (MIN_SEED <= params["seed"] <= MAX_SEED)):
                        num_runs -= 1
                        continue
                    policy, dset_size = params["policy_size"], params["dataset_size"]
                    agg_key = (policy, dset_size)

                    latent_stats_file = run_dir / "latent" / "viz_stats.pkl"
                    if latent_stats_file.exists():
                        try:
                            with open(latent_stats_file, "rb") as f:
                                stats = pickle.load(f)
                            length_stat = np.asarray(stats.get("length", []))
                            if length_stat.size > 0 and np.all(length_stat == 999):
                                collapsed_runs.append(run_dir.name)
                                collapsed_policy_counts[policy] += 1
                                collapsed_dataset_counts[dset_size] += 1
                                continue

                            run_counts[agg_key]["latent"] += 1
                            for name, vals in stats.items():
                                if np.asarray(vals).size > 0:
                                    agg_stats[name][agg_key]["latent"].extend(vals)
                        except Exception as e:
                            print(f"  [Error] Could not load {latent_stats_file}: {e}")

                    selected_stats_file = (
                        SELECTED_POLICIES_DIR
                        / run_dir.name
                        / f"keep_{percentile}p"
                        / "selected_stats.pkl"
                    )
                    if selected_stats_file.exists():
                        try:
                            with open(selected_stats_file, "rb") as f:
                                stats = pickle.load(f)
                            run_counts[agg_key]["selected"] += 1
                            for name, vals in stats.items():
                                if np.asarray(vals).size > 0:
                                    agg_stats[name][agg_key]["selected"].extend(vals)
                        except Exception as e:
                            print(
                                f"  [Error] Could not load {selected_stats_file}: {e}"
                            )

                print("\n--- Latent Space Collapse Summary ---")
                total_collapsed = len(collapsed_runs)
                print(f"Found {total_collapsed}/{num_runs} collapsed runs.")
                if total_collapsed > 0:
                    print("  Breakdown by Policy Size:")
                    for size in POLICY_SIZES:
                        print(
                            f"    - {size:<7}: {collapsed_policy_counts[size]} run(s)"
                        )
                    print("  Breakdown by Dataset Size:")
                    for size in DATASET_SIZES:
                        print(
                            f"    - {size:<6}: {collapsed_dataset_counts[size]} run(s)"
                        )

                print("\n--- Aggregated Statistics & Range Coverage ---")
                if not agg_stats:
                    print("No data to report.")
                    continue

                for stat_name, group_data in sorted(agg_stats.items()):
                    print(f"\n  ### Stat: '{stat_name}' ###")
                    sorted_groups = sorted(
                        group_data.items(),
                        key=lambda item: (POLICY_SIZES.index(item[0][0]), item[0][1]),
                    )

                    for (policy, dset_size), data_sources in sorted_groups:
                        print(f"  - Policy: {policy:<7} | Dataset: {dset_size:<6}")

                        latent_vals, selected_vals = (
                            data_sources["latent"],
                            data_sources["selected"],
                        )

                        if selected_vals:
                            std, min_v, max_v = (
                                np.std(selected_vals),
                                np.min(selected_vals),
                                np.max(selected_vals),
                            )
                            print(
                                f"    - Selected Policies (Baseline): Runs: {run_counts[(policy, dset_size)]['selected']:<2} | Std Dev: {std: >8.4f} | Range: [{min_v: >8.4f}, {max_v: >8.4f}]"
                            )
                        else:
                            print(
                                "    - Selected Policies (Baseline): No valid data found."
                            )

                        if latent_vals:
                            std, min_v, max_v = (
                                np.std(latent_vals),
                                np.min(latent_vals),
                                np.max(latent_vals),
                            )
                            print(
                                f"    - Latent Grid:                  Runs: {run_counts[(policy, dset_size)]['latent']:<2} | Std Dev: {std: >8.4f} | Range: [{min_v: >8.4f}, {max_v: >8.4f}]"
                            )
                        else:
                            print(
                                "    - Latent Grid:                  No valid data found."
                            )

                        if latent_vals and selected_vals:
                            min_latent, max_latent = (
                                np.min(latent_vals),
                                np.max(latent_vals),
                            )
                            min_selected, max_selected = (
                                np.min(selected_vals),
                                np.max(selected_vals),
                            )

                            baseline_range = max_selected - min_selected

                            upper_bound_covered = max_latent - min_selected
                            upper_bound_coverage = safe_divide(
                                upper_bound_covered, baseline_range
                            )

                            lower_bound_covered = max_selected - min_latent
                            lower_bound_coverage = safe_divide(
                                lower_bound_covered, baseline_range
                            )

                            print(
                                f"    - Range Coverage %:             [Lower Bound: {lower_bound_coverage: >7.1%}] [Upper Bound: {upper_bound_coverage: >7.1%}]"
                            )


if __name__ == "__main__":
    analyze_experiments()
