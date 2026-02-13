import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

current_path = Path(os.path.abspath(__file__)).parent
project_root = current_path.parent
sys.path.append(project_root.as_posix())

from compression_autoencoder.utils.evaluation import multi_reward_evaluate
from compression_autoencoder.utils.misc import (
    load_stored_params,
    resolve_source_dir,
    set_seeds,
)
from scripts.constants import INPUT_SCALERS, WRAPPER_CLASSES

stored_params = load_stored_params(current_path)


def prep_arg_parser() -> argparse.ArgumentParser:
    """Prepare the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate selected policies from 'keep_10p' subfolders."
    )
    defaults = stored_params["defaults"]
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults["seed"],
        help="Seed for the evaluation RNG.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=defaults["num_envs"],
        help="Number of environments to run in parallel for evaluation.",
    )
    parser.add_argument(
        "--num_jobs",
        type=int,
        default=defaults["num_jobs"],
        help="Number of CPU jobs to use for evaluation.",
    )
    parser.add_argument(
        "--stats",
        nargs="*",
        default=defaults["stats"],
        help="List of statistics to collect during evaluation (e.g., 'reward').",
    )
    parser.add_argument(
        "--filter_seeds",
        action="store_true",
        help="If set, only evaluate policies generated with seed >= 100.",
    )
    return parser


def main() -> None:
    """Main execution function."""
    args = prep_arg_parser().parse_args()
    set_seeds(args.seed)

    base_path = project_root / "selected_policies"
    if not base_path.is_dir():
        print(f"Error: Base path '{base_path}' not found.")
        sys.exit(1)

    # Find all 'selected_weights.npy' files within the specified structure
    weights_files = list(
        base_path.glob("Reacher-v5_medium_large_100000_seed_*/*/selected_weights.npy")
    )

    if not weights_files:
        print(f"No 'keep_10p/selected_weights.npy' files found under '{base_path}'.")
        return

    print(f"Found {len(weights_files)} policy sets to evaluate.")

    for weights_path in weights_files:
        policy_dir = weights_path.parent.parent
        print(f"\n--- Processing: {policy_dir.name} ---")

        # Load policy-specific arguments from its corresponding args.yml
        with open(policy_dir / "selection_args.yml") as f:
            selection_args = yaml.load(f, Loader=yaml.FullLoader)

        generation_dir = resolve_source_dir(
            selection_args["source_dir"], project_root, current_path
        )
        with open(generation_dir / "args.yml") as f:
            policy_args = yaml.load(f, Loader=yaml.FullLoader)
        if policy_args["seed"] < 100 and args.filter_seeds:
            print(f"Skipping policies generated with seed {policy_args['seed']}.")
            continue
        # Check if the stats file already exists
        output_filename = "selected_stats.pkl"
        output_path = weights_path.parent / output_filename
        if output_path.exists():
            print(f"Stats file already exists at {output_path}. Skipping evaluation.")
            # continue

        # Load policy weights from the .npy file
        try:
            policies_weights_np = np.load(weights_path)
            policies_weights = torch.tensor(policies_weights_np, dtype=torch.float32)
            print(
                f"Loaded {policies_weights.shape[0]} policies from {weights_path.name}."
            )
        except Exception as e:
            print(f"Error loading weights from {weights_path}: {e}. Skipping.")
            continue

        # Run the evaluation using the loaded parameters
        print("Starting evaluation...")
        stats = multi_reward_evaluate(
            env_id=policy_args["env"],
            wrapper_class=WRAPPER_CLASSES[policy_args["env"]],
            seed=args.seed,
            layer_shapes=[tuple(ls) for ls in policy_args["layer_shapes"]],
            activation_fn=policy_args["activation_func"],
            last_activation_fn=policy_args["last_activation_func"],
            policies_weights=policies_weights,
            stats_to_collect=args.stats,
            input_scaler=INPUT_SCALERS[policy_args["env"]],
            eval_batch_size=args.num_envs,
            n_jobs=args.num_jobs,
        )
        print("Evaluation complete.")

        # Save the evaluation results in the same 'keep_10p' folder
        with open(output_path, "wb") as f:
            pickle.dump(stats, f)

        print(f"Saved evaluation results to: {output_path}")

        # Print a summary of the results
        for stat_name, values in stats.items():
            min_val = np.min(values)
            max_val = np.max(values)
            print(
                f"  - Summary for '{stat_name}': Min={min_val:.2f}, Max={max_val:.2f}"
            )


if __name__ == "__main__":
    main()
