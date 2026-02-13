import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def load_data_to_dataframe(
    folder_path: str, algorithms: dict[str, str]
) -> pd.DataFrame:
    """
    Loads raw data from multiple .npz files into a single long-form Pandas DataFrame.

    Args:
        folder_path: Directory containing the .npz files.
        algorithms: A dictionary mapping plot labels to filenames.

    Returns:
        A long-form DataFrame suitable for Seaborn.
    """
    all_data_list: list[pd.DataFrame] = []

    for label, filename in algorithms.items():
        filepath = os.path.join(folder_path, filename)
        if not os.path.exists(filepath):
            print(f"Warning: File not found for '{label}': {filepath}")
            continue

        data = np.load(filepath)
        timesteps = data["timesteps"]
        all_rewards = data["all_rewards"]
        n_runs, n_timesteps = all_rewards.shape

        # Create a DataFrame for the current algorithm's data
        # Each row represents a single reward value at a specific timestep for a specific run
        df = pd.DataFrame(
            {
                "Timestep": np.tile(timesteps, n_runs),
                "Reward": all_rewards.flatten(),
                "Algorithm": label,
                "Run": np.arange(n_runs).repeat(n_timesteps),
            }
        )
        all_data_list.append(df)

    if not all_data_list:
        raise FileNotFoundError(
            f"No data files found in the specified directory: {folder_path}"
        )

    return pd.concat(all_data_list, ignore_index=True)


def plot_performance(
    color_map, folder_path: str, output_file: str = "performance_plot_seaborn.pdf"
) -> None:
    """
    Generates a publication-quality plot from raw experiment data using seaborn.lineplot.
    """
    # --- Plotting Setup ---
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 16,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 12,
            "figure.figsize": (10, 6),
        }
    )
    algo_order = [
        "Latent PGPE 1D",
        "Latent PGPE 2D",
        "Latent PGPE 3D",
        "DDPG",
        "PPO",
        "SAC",
        "TD3",
        "Parameter PGPE",
        "Latent PGPE 5D",
        "Latent PGPE 8D",
    ]

    # --- Data Definition ---
    algorithms = {
        "Latent PGPE 1D": "latent_1.npz",
        "Latent PGPE 2D": "latent_2.npz",
        "Latent PGPE 3D": "latent_3.npz",
        "Latent PGPE 5D": "latent_5.npz",
        "Latent PGPE 8D": "latent_8.npz",
        "Parameter PGPE": "PGPE.npz",
        "PPO": "ppo.npz",
        "SAC": "sac.npz",
        "TD3": "td3.npz",
        "DDPG": "ddpg.npz",
    }
    wide_dash = (3, 2)
    linestyles = {
        "Latent PGPE 1D": wide_dash,  # Dashed
        "Latent PGPE 2D": wide_dash,  # Dotted
        "Latent PGPE 3D": wide_dash,  # Dash-dot
        "Latent PGPE 5D": wide_dash,  # Long dash
        "Latent PGPE 8D": wide_dash,  # Dash-dot-dot
        "Parameter PGPE": "",  # Solid
        "PPO": "",  # Solid
        "SAC": "",  # Solid
        "TD3": "",  # Solid
        "DDPG": "",  # Solid
    }

    # --- Data Loading & Plotting ---
    try:
        master_df = load_data_to_dataframe(folder_path, algorithms)
    except FileNotFoundError as e:
        print(e)
        return

    master_df["Algorithm"] = pd.Categorical(
        master_df["Algorithm"], categories=algo_order, ordered=True
    )
    master_df = master_df.sort_values(by=["Algorithm", "Timestep"])

    fig, ax = plt.subplots()

    # The magic happens in this one line!
    # 'hue' controls color, 'style' controls line pattern.
    # errorbar=('ci', 95) automatically computes the 95% bootstrapped confidence interval.
    sns.lineplot(
        data=master_df,
        x="Timestep",
        y="Reward",
        hue="Algorithm",
        hue_order=algo_order,
        dashes=linestyles,
        style="Algorithm",  # Assigns different line styles (solid, dashed, etc.)
        palette=color_map,
        ax=ax,
        err_kws={
            "alpha": 0.15,
        },
        errorbar=("ci", 95),
        linewidth=2,
        seed=42,  # For reproducibility of the confidence intervals
        legend=False,
    )

    best_file_path = os.path.join(folder_path, "best.npy")
    if os.path.exists(best_file_path):
        try:
            best_scores = np.load(best_file_path)

            # 1. Compute Mean and 95% CI
            mean_best = np.mean(best_scores)
            if len(best_scores) > 1:
                std_err = stats.sem(best_scores)
                # Calculate 95% CI using t-distribution
                ci_h = std_err * stats.t.ppf((1 + 0.95) / 2.0, len(best_scores) - 1)
            else:
                ci_h = 0

            # 2. Define Baseline Style
            baseline_color = "#333333"  # Dark Charcoal (Neutral, High Contrast)
            baseline_style = "--"  # Standard dashed line

            # 3. Plot the Mean Line
            ax.axhline(
                y=mean_best,
                color=baseline_color,
                linestyle=baseline_style,
                linewidth=1.5,
                label="Best in Dataset",
                alpha=0.8,
                zorder=1,  # Ensure it's behind the main curves if they overlap
            )

            # 4. Plot the CI Band (Shaded Region)
            ax.axhspan(
                ymin=mean_best - ci_h,
                ymax=mean_best + ci_h,
                color=baseline_color,
                alpha=0.1,  # Very faint transparent band
                linewidth=0,
                zorder=0,
            )

        except Exception as e:
            print(f"Could not plot best baseline: {e}")

    # --- Final Touches ---
    ax.set_xlim(left=0, right=100_000)
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Return")
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    # --- Save and Show ---
    try:
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Plot successfully saved to '{output_file}'")
    except Exception as e:
        print(f"Error saving plot: {e}")

    plt.show()


def generate_legend(
    entries, output_filename: str, base_dir: str = "baselines", fontsize: int = 100
):
    """
    Generates and saves a standalone legend from a dictionary of entries.
    """
    # Dynamically set a wide figsize based on the number of legend entries
    figsize_width = len(entries) * 2  # Heuristic for a wide layout
    figsize_height = 1
    fig, ax = plt.subplots(figsize=(figsize_width, figsize_height))

    lines = []
    labels = []
    for label, properties in entries.items():
        if "lw" not in properties and "linewidth" not in properties:
            properties["lw"] = 50
        lines.append(plt.Line2D([0], [0], **properties))
        labels.append(label)

    ax.legend(
        lines, labels, ncol=len(labels), frameon=False, loc="center", fontsize=fontsize
    )
    ax.axis("off")

    legend_file_path = os.path.join(base_dir, output_filename)
    fig.savefig(legend_file_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Legend successfully saved to '{legend_file_path}'")


if __name__ == "__main__":
    # --- Main Execution ---
    DATA_FOLDER = "RC_performances"  # Change to 'MC_performances' for MC results
    LEGEND_ONLY = False
    main_algos = [
        "Latent PGPE 1D",
        "Latent PGPE 2D",
        "Latent PGPE 3D",
        "DDPG",
        "PPO",
        "SAC",
        "TD3",
        "Parameter PGPE",
        "Latent PGPE 5D",
        "Latent PGPE 8D",
    ]
    colors = {
        "vermillion": "#D55E00",
        "orange": "#E69F00",
        "purple": "#CC79A7",
        "yellow": "#F0E442",  # Often too bright for lines, we darken it slightly below
        "gold": "#D4C937",  # Darkened version of Okabe yellow for visibility
        "blue": "#0072B2",
        "sky_blue": "#56B4E9",
        "green": "#009E73",
        "black": "#000000",
        "grey": "#7F7F7F",
    }
    master_color_map = {
        # --- The New Method (Warm Colors) ---
        "Latent PGPE 1D": colors["vermillion"],
        "Latent PGPE 2D": colors["orange"],
        "Latent PGPE 3D": colors["purple"],
        "Latent PGPE 5D": colors["blue"],
        "Latent PGPE 8D": "#AA4499",  # Paul Tol Purple (Distinct addition)
        # --- The Baselines (Cool/Neutral Colors) ---
        "DDPG": colors["green"],
        "PPO": colors["blue"],
        "SAC": colors["sky_blue"],
        "TD3": colors["black"],
        "Parameter PGPE": colors["grey"],
        "Best in Dataset": "#333333",
    }

    if DATA_FOLDER == "MC_performances":
        reward_types = ["left", "standard", "height", "speed"]
    else:
        reward_types = ["speed", "radial_speed", "rot_cw", "rot_ccw"]

    if not LEGEND_ONLY:
        for reward_type in reward_types:
            output_path = f"{DATA_FOLDER}/performance_plot_{reward_type}.pdf"
            plot_performance(
                color_map=master_color_map,
                folder_path=DATA_FOLDER + f"/{reward_type}",
                output_file=output_path,
            )

    # Case 3: All algorithms, mixing colors and styles in one legend
    legend_3_entries = {}
    if DATA_FOLDER == "MC_performances":
        dashed_algos = [
            "Latent PGPE 1D",
            "Latent PGPE 2D",
            "Latent PGPE 3D",
            "Best in Dataset",
        ]
        solid_algos = ["DDPG", "PPO", "SAC", "TD3", "Parameter PGPE"]
        arch_styles = [(0, (1, 1)), (0, (1, 1)), (0, (1, 1)), (0, (1, 1))]
    else:
        dashed_algos = [
            "Latent PGPE 1D",
            "Latent PGPE 2D",
            "Latent PGPE 3D",
            "Latent PGPE 5D",
            "Latent PGPE 8D",
            "Best in Dataset",
        ]
        solid_algos = ["SAC", "Parameter PGPE"]
        arch_styles = [
            (0, (1, 1)),
            (0, (1, 1)),
            (0, (1, 1)),
            (0, (1, 1)),
            (0, (1, 1)),
            (0, (1, 1)),
        ]

    for i, algo in enumerate(dashed_algos):
        legend_3_entries[algo] = {
            "color": master_color_map[algo],
            "linestyle": arch_styles[i],
        }

    for algo in solid_algos:
        legend_3_entries[algo] = {"color": master_color_map[algo], "linestyle": "-"}

    generate_legend(
        legend_3_entries,
        base_dir=DATA_FOLDER,
        output_filename="legend_mixed_color_style.pdf",
    )
