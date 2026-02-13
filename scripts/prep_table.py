import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# --- Configuration ---
ENV_NAME = "MountainCarContinuous-v0"

LR = 0.0001
PERCENTILE = 10

# Variables for the table axes
POLICY_SIZES = ["small", "medium", "large"]
DATASET_SIZES = [10000, 50000, 100000]
DIMS = [1, 2, 3]
REWARD_TYPES = ["left"]

# Directory and seed configuration
BASE_DIR = Path(".")
SELECTED_POLICIES_DIR = Path("selected_policies")
MIN_SEED, MAX_SEED = 0, 27


def safe_divide(numerator: float, denominator: float) -> float:
    """Performs division, returning 0.0 if the denominator is zero."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def parse_run_name(run_name: str) -> dict[str, Any] | None:
    """Parses env, policy size, and dataset size from a directory name."""
    # Updated pattern to specifically match the ENV_NAME at the start of the run name.
    pattern = re.compile(
        r"{env_name}_({policy_sizes})_({dataset_sizes})_seed_(\d+)".format(
            env_name=re.escape(ENV_NAME),  # Use re.escape for safety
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


def analyze_and_generate_table() -> None:
    """
    Aggregates experiment data to compute average coverage and prints LaTeX table rows.
    """
    # Nested defaultdict to store coverage values: shape -> size -> reward -> dim -> [coverages]
    results = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )

    # 1. --- Data Collection ---
    print(f"Analyzing environment: {ENV_NAME}")
    for dim in DIMS:
        exp_name = f"trained_autoencoders_keep_{PERCENTILE}p_lr_{LR}_dim_{dim}"
        exp_path = BASE_DIR / exp_name

        if not exp_path.is_dir():
            print(f"Warning: Directory not found, skipping: {exp_path}")
            continue

        for run_dir in exp_path.iterdir():
            if not run_dir.is_dir():
                continue

            params = parse_run_name(run_dir.name)
            if not (params and MIN_SEED <= params["seed"] <= MAX_SEED):
                continue

            shape, size = params["policy_size"], params["dataset_size"]

            # Load latent (evaluation) and selected (baseline) stats
            try:
                latent_stats_file = run_dir / "latent" / "viz_stats.pkl"
                selected_stats_file = (
                    SELECTED_POLICIES_DIR
                    / run_dir.name
                    / f"keep_{PERCENTILE}p"
                    / "selected_stats.pkl"
                )

                if not latent_stats_file.exists() or not selected_stats_file.exists():
                    continue

                with open(latent_stats_file, "rb") as f:
                    latent_stats = pickle.load(f)
                with open(selected_stats_file, "rb") as f:
                    selected_stats = pickle.load(f)

                # Calculate coverage for each reward type
                for reward in REWARD_TYPES:
                    latent_vals = latent_stats.get(reward)
                    selected_vals = selected_stats.get(reward)

                    if (
                        latent_vals
                        and selected_vals
                        and np.asarray(latent_vals).size > 0
                        and np.asarray(selected_vals).size > 0
                    ):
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
                        coverage = safe_divide(upper_bound_covered, baseline_range)

                        results[shape][size][reward][dim].append(coverage)

            except Exception as e:
                print(f"Error processing {run_dir.name} for dim {dim}: {e}")

    # 2. --- LaTeX Table Row Generation ---
    print("\n" + "=" * 50)
    print("        LaTeX Table Rows (data only)        ")
    print("=" * 50 + "\n")

    for i, shape in enumerate(POLICY_SIZES):
        for j, size in enumerate(DATASET_SIZES):
            row_parts = []

            if j == 0:
                shape_str = shape.capitalize()
                row_parts.append(
                    f"\\multirow{{3}}*{{\\rotatebox{{90}}{{{shape_str}}}}}"
                )

            size_str = f"{size // 1000}k"
            row_parts.append(f"& {size_str:<4}")

            for reward in REWARD_TYPES:
                for dim in DIMS:
                    coverages = results[shape][size][reward][dim]
                    if coverages:
                        avg_coverage = np.mean(coverages)
                        std_coverage = f"{np.std(coverages):.2f}"
                        std_coverage = std_coverage.lstrip("0")
                        cell_value = (
                            f"${avg_coverage:.2f}_{{\\tiny{{\\pm {std_coverage}}}}}$"
                        )
                    else:
                        cell_value = " N/A "
                    row_parts.append(f"& {cell_value}")

            print(" ".join(row_parts) + " \\\\")

        if i < len(POLICY_SIZES) - 1:
            print("\\midrule")

    print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    analyze_and_generate_table()
