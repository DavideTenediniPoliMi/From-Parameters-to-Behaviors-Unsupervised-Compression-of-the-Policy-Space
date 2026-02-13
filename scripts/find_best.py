import os
import pickle

import numpy as np

# Define the root directory where all the experiment folders reside.
BASE_DIR = "selected_policies"


def find_best_policy_performances(
    base_dir: str = BASE_DIR, experiment_ids: list[str] = None
) -> dict[str, dict[str, float]]:
    """
    Navigates experiment folders based on a provided list of exact identifiers,
    loads selected_stats.pkl, and finds the maximum policy performance for
    each reward task per dataset/seed.

    Args:
        base_dir: The root directory containing all seed folders.
        experiment_ids: A list of exact folder names (identifiers) to process.

    Returns:
        A dictionary mapping the dataset identifier to a dictionary of best scores
        for each reward task.
    """

    all_best_scores: dict[str, dict[str, float]] = {}

    if experiment_ids is None:
        print("Error: No experiment identifiers provided.")
        return all_best_scores

    print(f"Searching for datasets in: {os.path.abspath(base_dir)}\n")

    if not os.path.exists(base_dir):
        print(f"Error: Base directory '{base_dir}' not found.")
        return all_best_scores

    # Iterate through the provided list of exact folder names
    for dataset_identifier in experiment_ids:
        full_path = os.path.join(base_dir, dataset_identifier)

        # Check if the exact path exists as a directory
        if os.path.isdir(full_path):
            # Construct the path to the target pickle file
            stats_path = os.path.join(full_path, "keep_10p", "selected_stats.pkl")

            if os.path.exists(stats_path):
                try:
                    with open(stats_path, "rb") as f:
                        # stats_data is Dict[reward_name, List[performances]]
                        stats_data: dict[str, list[float]] = pickle.load(f)

                    best_scores_for_seed: dict[str, float] = {}

                    # Find the max performance for each reward task
                    for reward_name, performances in stats_data.items():
                        if len(performances) > 0:
                            # Note: The original implementation stored max directly
                            best_scores_for_seed[reward_name] = max(performances)

                    all_best_scores[dataset_identifier] = best_scores_for_seed

                except Exception as e:
                    print(f"Warning: Could not process {stats_path}. Error: {e}")
            else:
                print(f"Skipping: {stats_path} not found for {dataset_identifier}.")
        else:
            print(f"Skipping: Directory '{dataset_identifier}' not found in base path.")

    return all_best_scores


def print_results(results: dict[str, dict[str, float]]):
    """Prints the extracted results in a clean, structured format."""

    if not results:
        print("No results found.")
        return

    # Determine all unique reward names for header consistency
    all_reward_names = set()
    for scores in results.values():
        all_reward_names.update(scores.keys())

    # Sort tasks alphabetically
    sorted_rewards = sorted(list(all_reward_names))

    # Define widths for clean table formatting
    # Using a minimum width if no results exist
    id_width = max(len(id_) for id_ in results) if results.keys() else 30
    task_width = 15
    score_width = 15

    # --- Header ---
    header = f"{'Dataset Identifier':<{id_width}} | {'Task':<{task_width}} | {'Best Score':>{score_width}}"
    separator = "-" * (id_width + task_width + score_width + 4)

    print("\n--- Best Policy Performance per Dataset ---\n")
    print(header)
    print(separator)

    # --- Data Rows ---
    for dataset_id, scores in sorted(results.items()):
        first_task = True
        for reward_name in sorted_rewards:
            score = scores.get(reward_name, "N/A")
            score_display = f"{score:.4f}" if isinstance(score, float) else score

            # Print dataset ID only on the first row for that dataset
            dataset_display = dataset_id if first_task else ""

            print(
                f"{dataset_display:<{id_width}} | {reward_name:<{task_width}} | {score_display:>{score_width}}"
            )
            first_task = False

        # Add a blank line separator between datasets for readability
        print()


def aggregate_and_save_best_scores(
    results: dict[str, dict[str, float]], output_dir: str
) -> None:
    """
    Aggregates the best scores across all seeds, grouping by reward name,
    and saves each group as a separate .npy file in the output_dir.
    """
    if not results:
        print("No results to aggregate.")
        return

    # 1. Collect all scores, grouped by reward name
    aggregated_scores: dict[str, list[float]] = {}

    # Iterate through seeds (dataset_id)
    for dataset_id, scores_by_task in results.items():
        # Iterate through tasks (reward_name)
        for reward_name, max_score in scores_by_task.items():
            if reward_name not in aggregated_scores:
                aggregated_scores[reward_name] = []

            # Append the max score for this seed/task
            aggregated_scores[reward_name].append(max_score)

    # 2. Save each aggregated list as a NumPy array
    os.makedirs(output_dir, exist_ok=True)

    for reward_name, scores_list in aggregated_scores.items():
        # Clean up reward name for safe filename
        safe_name = reward_name.replace("-", "_").replace(" ", "_").lower()
        filepath = os.path.join(output_dir, f"{safe_name}.npy")

        # Save the list as a NumPy array
        np.save(filepath, np.array(scores_list))
        print(f"Saved aggregated best scores for '{reward_name}' to {filepath}")

    print(
        f"\nSuccessfully aggregated and saved best scores for {len(aggregated_scores)} reward types."
    )


def find_latent_best_policy_performances(
    base_dir: str = "selected_policies",
    tag: str = "HC",
    experiment_ids: list[str] = None,
) -> dict[str, dict[str, float]]:
    """
    Navigates experiment folders based on a provided list of exact identifiers,
    looks inside the 'latent_HC' subfolder, loads viz_stats.pkl, and finds
    the maximum policy performance (best policy found in the latent space)
    for each reward task per dataset/seed.

    Args:
        base_dir: The root directory containing all seed folders.
        experiment_ids: A list of exact folder names (identifiers) to process.

    Returns:
        A dictionary mapping the dataset identifier to a dictionary of best scores
        for each reward task.
    """
    all_best_scores: dict[str, dict[str, float]] = {}

    if experiment_ids is None:
        print("Error: No experiment identifiers provided.")
        return all_best_scores

    print(f"Searching for latent policies in: {os.path.abspath(base_dir)}\n")

    if not os.path.exists(base_dir):
        print(f"Error: Base directory '{base_dir}' not found.")
        return all_best_scores

    for dataset_identifier in experiment_ids:
        full_path = os.path.join(base_dir, dataset_identifier)

        if os.path.isdir(full_path):
            # NEW PATH: Look inside latent_HC for viz_stats.pkl
            stats_path = os.path.join(full_path, f"latent_{tag}", "viz_stats.pkl")

            if os.path.exists(stats_path):
                try:
                    with open(stats_path, "rb") as f:
                        # stats_data is Dict[reward_name, List[performances]]
                        stats_data: dict[str, list[float]] = pickle.load(f)

                    best_scores_for_seed: dict[str, float] = {}

                    # Find the max performance (best policy) in the sampled latent space
                    for reward_name, performances in stats_data.items():
                        if len(performances) > 0:
                            best_scores_for_seed[reward_name] = max(performances)

                    all_best_scores[dataset_identifier] = best_scores_for_seed

                except Exception as e:
                    print(f"Warning: Could not process {stats_path}. Error: {e}")
            else:
                print(f"Skipping: {stats_path} not found for {dataset_identifier}.")
        else:
            print(f"Skipping: Directory '{dataset_identifier}' not found in base path.")

    return all_best_scores


def compute_generalization_stats(
    dataset_max_scores: dict[str, dict[str, float]],
    latent_max_scores: dict[str, dict[str, float]],
    n_boot: int = 5000,
) -> dict[str, dict[str, float]]:
    """
    Computes the generalization ratio (Latent Max / Dataset Max) for each seed
    and task, then calculates the mean and bootstrapped 95% CI of the ratio
    across all seeds.

    Args:
        dataset_max_scores: Max scores from the original dataset per seed/task.
        latent_max_scores: Max scores from the sampled latent space per seed/task.
        n_boot: Number of bootstrap samples for CI calculation.

    Returns:
        A dictionary keyed by task (reward_name), with values containing
        the mean ratio, and 95% CI bounds.
    """

    task_ratios: dict[str, list[float]] = {}

    # 1. Calculate Generalization Ratio (L_i / D_i) for each seed (i) and task (t)
    for seed_id in dataset_max_scores:
        if seed_id in latent_max_scores:
            d_scores = dataset_max_scores[seed_id]
            l_scores = latent_max_scores[seed_id]

            for task, d_max in d_scores.items():
                l_max = l_scores.get(task)

                # Check for zero division and valid scores
                if d_max > 0.0 and l_max is not None:
                    ratio = l_max / d_max
                    if task not in task_ratios:
                        task_ratios[task] = []
                    task_ratios[task].append(ratio)

    # 2. Compute Mean and Bootstrapped CI for the Ratio (Grouped by Task)
    generalization_results: dict[str, dict[str, float]] = {}

    for task, ratios in task_ratios.items():
        ratios_array = np.array(ratios)
        n_seeds = len(ratios_array)

        if n_seeds < 2:
            generalization_results[task] = {
                "mean_ratio": ratios_array[0],
                "ci_low": ratios_array[0],
                "ci_high": ratios_array[0],
            }
            continue

        # Bootstrapping (5000 samples)
        rng = np.random.default_rng()
        boot_indices = rng.integers(0, n_seeds, size=(n_boot, n_seeds))

        # Resample and calculate the mean ratio for each bootstrap sample
        boot_means = np.array([ratios_array[idx].mean() for idx in boot_indices])

        # Calculate final metrics
        mean_ratio = ratios_array.mean()
        ci_low = np.percentile(boot_means, 2.5)
        ci_high = np.percentile(boot_means, 97.5)

        generalization_results[task] = {
            "mean_ratio": mean_ratio,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }

    return generalization_results


def print_generalization_results(results: dict[str, dict[str, float]]):
    """Prints the generalization statistics in a clean table."""
    print("\n--- Generalization Ratio (Latent Max / Dataset Max) ---\n")
    print(f"{'Task':<15} | {'Mean Ratio (L/D)':>20} | {'95% CI Range':>20}")
    print("-" * 60)

    for task, metrics in sorted(results.items()):
        mean_r = metrics["mean_ratio"]
        ci_low = metrics["ci_low"]
        ci_high = metrics["ci_high"]

        status = (
            "Generalizes"
            if ci_low > 1.0
            else ("Equivalent" if ci_high > 1.0 else "Sub-optimal")
        )

        print(f"{task:<15} | {mean_r:^20.4f} | ({ci_low:.4f} to {ci_high:.4f})")

    print("-" * 60)


if __name__ == "__main__":
    ENV_NAME = "HalfCheetah-v5"
    POLICY_SIZE = "medium"
    DATASET_SIZE = 10000
    SEEDS = range(10)
    TAGS = {
        "HalfCheetah-v5": "HC",
        "Hopper-v5": "HP",
    }
    DIMS = [5, 8, 16]

    # Dynamically generate the list of experiment folders
    EXPERIMENT_IDS = [
        f"{ENV_NAME}_{POLICY_SIZE}_{DATASET_SIZE}_seed_{seed}" for seed in SEEDS
    ]

    # --- 1. Find the best policy scores for each seed ---
    best_performances = find_best_policy_performances(
        base_dir=BASE_DIR, experiment_ids=EXPERIMENT_IDS
    )

    # --- 2. Aggregate scores by reward and save to .npy files ---

    # Define the output directory for the aggregated .npy files
    AGGREGATE_OUTPUT_DIR = os.path.join(BASE_DIR, "aggregated_best_data")

    aggregate_and_save_best_scores(
        results=best_performances, output_dir=AGGREGATE_OUTPUT_DIR
    )

    for dim in DIMS:
        print(f"\n=== Latent Space Dimension: {dim} ===\n")
        latent_best_performances = find_latent_best_policy_performances(
            base_dir=f"trained_autoencoders_keep_10p_lr_0.0001_dim_{dim}",
            experiment_ids=EXPERIMENT_IDS,
            tag=TAGS[ENV_NAME],
        )

        generalization_results = compute_generalization_stats(
            dataset_max_scores=best_performances,
            latent_max_scores=latent_best_performances,
        )
        print_generalization_results(generalization_results)
