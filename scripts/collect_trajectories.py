import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

current_path = Path(os.path.abspath(__file__)).parent
project_root = current_path.parent
sys.path.append(project_root.as_posix())

from compression_autoencoder.utils.evaluation import collect_trajectories
from compression_autoencoder.utils.misc import (
    load_stored_params,
    resolve_source_dir,
    set_seeds,
)
from scripts.constants import INPUT_SCALERS, WRAPPER_CLASSES

stored_params = load_stored_params(current_path)


def prep_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect trajectories from policies.")
    defaults = stored_params["defaults"]
    parser.add_argument(
        "--source_dir",
        type=str,
        help="Location of directory that contains the generated policies' files",
        required=True,
    )
    parser.add_argument(
        "--num_jobs",
        type=int,
        default=defaults["num_jobs"],
        help="Number of CPU jobs to run in parallel",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=defaults["num_envs"],
        help="Number of policies to evaluate in parallel on one device (batch size)",
    )
    parser.add_argument(
        "--n_eval_states",
        type=int,
        default=3000,
        help="Number of evaluation states to sample and save from collected trajectories",
    )
    parser.add_argument(
        "--seed", type=int, default=defaults["seed"], help="Seed for RNG"
    )
    return parser


def main() -> None:
    args = prep_arg_parser().parse_args()
    source_dir = resolve_source_dir(args.source_dir, project_root, current_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = set_seeds(args.seed)

    # Load policy parameters
    with open(source_dir / "args.yml") as f:
        policy_args = yaml.load(f, Loader=yaml.SafeLoader)

    # Select random chunk
    num_chunks = policy_args["num_policies"] // policy_args["chunk_size"]
    chunk_id = rng.integers(0, num_chunks)

    # Load weights
    weights = np.load(source_dir / f"weights_{chunk_id}.npy")
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    states = collect_trajectories(
        env_id=stored_params["env"],
        wrapper_class=WRAPPER_CLASSES[stored_params["env"]],
        seed=args.seed,
        layer_shapes=policy_args["layer_shapes"],
        activation_fn=policy_args["activation_func"],
        last_activation_fn=policy_args["last_activation_func"],
        policies_weights=weights_tensor,
        eval_batch_size=args.num_envs,
        input_scaler=INPUT_SCALERS[stored_params["env"]],
        n_jobs=args.num_jobs,
    )

    # Save states and actions
    dest_dir = source_dir / "collected_trajectories"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Sample random states from all trajectories
    states = states.reshape(-1, states.shape[-1])
    idx = rng.choice(states.shape[0], size=args.n_eval_states, replace=False)
    states = states[idx]

    np.save(dest_dir / "states.npy", states)

    # Save params for reproducibility
    collection_args = vars(args)
    with open(dest_dir / "collection_args.yml", "w") as f:
        yaml.dump(collection_args, f, sort_keys=False)


if __name__ == "__main__":
    main()
