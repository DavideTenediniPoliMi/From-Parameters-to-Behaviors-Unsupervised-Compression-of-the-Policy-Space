import os
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def aggregate_raw_results(root_dir: Path) -> pd.DataFrame:
    """
    Parses all experiment folders and aggregates the raw reward series
    (timesteps and values) into a DataFrame without processing.
    """
    all_runs = []
    pattern = re.compile(r"_(\w+)_(\d+)_seed_(\d+)_dim_(\d+)$")

    for base_folder in root_dir.iterdir():
        if not base_folder.is_dir():
            continue
        match = pattern.search(base_folder.name)
        if not match:
            continue

        shape, dim, seed, ldim = match.groups()

        for reward_folder in base_folder.iterdir():
            if not reward_folder.is_dir():
                continue

            reward_type = reward_folder.name
            history_file = reward_folder / "pgpe_histories.pkl"
            if not history_file.exists():
                continue

            with open(history_file, "rb") as f:
                history_data = pickle.load(f)[0]

            rewards_raw = np.array(history_data["val_reward"])
            if rewards_raw.size < 2:  # Need at least 2 points to interpolate
                continue

            all_runs.append(
                {
                    "shape": shape,
                    "ldim": int(ldim),
                    "dim": int(dim),
                    "seed": int(seed),
                    "reward_type": reward_type,
                    "reward_series": rewards_raw,
                }
            )

    return pd.DataFrame(all_runs)


import matplotlib.lines as mlines


def plot_publication_grid_no_smoothing(
    df: pd.DataFrame, reward_type: str, output_path: Path
):
    """
    Generates a publication-quality 3x3 facet grid by interpolating raw data,
    without applying any smoothing.
    """
    sns.set_theme(style="whitegrid", font_scale=1.1)

    df_subset = df[df["reward_type"] == reward_type]
    if df_subset.empty:
        print(f"No data for reward type: {reward_type}")
        return

    shape_order = ["small", "medium_large", "large"]
    ldim_order = sorted(df_subset["ldim"].unique())
    dim_order = sorted(df_subset["dim"].unique())

    palette = sns.color_palette("colorblind", n_colors=len(dim_order))
    dim_colors = {dim: color for dim, color in zip(dim_order, palette, strict=False)}

    fig, axes = plt.subplots(
        len(shape_order),
        len(ldim_order),
        figsize=(18, 15),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.05, "hspace": 0.05},
    )

    for ax in axes.flat:
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    fig.suptitle(
        f"PGPE Performance for Reward: '{reward_type}'",
        y=0.94,
        fontsize=20,
        weight="bold",
    )

    for i, shape in enumerate(shape_order):
        for j, ldim in enumerate(ldim_order):
            if len(shape_order) == 1 or len(ldim_order) == 1:
                ax = axes[j]
            else:
                ax = axes[i, j]

            if j == 0:
                ax.set_ylabel(
                    f"{shape.capitalize()} Network\n\nMean Reward", fontsize=14
                )
            if i == 0:
                ax.set_title(f"Latent Dim: {ldim}", fontsize=14, pad=10)

            ax.tick_params(axis="both", which="major", labelsize=10)
            ax.grid(True, which="both", linestyle="--", linewidth=0.5)

            for dim in dim_order:
                runs = df_subset[
                    (df_subset["shape"] == shape)
                    & (df_subset["ldim"] == ldim)
                    & (df_subset["dim"] == dim)
                ]

                if runs.empty:
                    continue

                all_series = runs["reward_series"].tolist()
                all_x = [series[:, 0] for series in all_series]

                common_x = np.linspace(
                    max(x[0] for x in all_x), max(x[-1] for x in all_x), 200
                )

                interpolated_rewards = []
                for series in all_series:
                    interp_y = np.interp(
                        common_x, series[:, 0], series[:, 1], right=series[-1, 1]
                    )
                    interpolated_rewards.append(interp_y)
                    ax.plot(
                        series[:, 0],
                        series[:, 1],
                        color=dim_colors[dim],
                        alpha=0.3,
                        linewidth=0.75,
                    )

                rewards_arr = np.array(interpolated_rewards)
                mean_rewards = np.mean(rewards_arr, axis=0)
                std_rewards = np.std(rewards_arr, axis=0)
                conf_interval = 1.96 * std_rewards / np.sqrt(len(runs))

                save_file = {"timesteps": common_x, "all_rewards": rewards_arr}
                os.makedirs(output_path.parent / reward_type, exist_ok=True)
                print(
                    "saving to",
                    os.path.join(
                        output_path.parent / reward_type, f"latent_{ldim}.npz"
                    ),
                )
                np.savez(
                    os.path.join(output_path.parent / reward_type, f"latent_{ldim}"),
                    **save_file,
                    allow_pickle=True,
                )

                # --- CHANGE 1: Removed conditional label from here ---
                ax.plot(common_x, mean_rewards, color=dim_colors[dim], linewidth=2.5)
                ax.fill_between(
                    common_x,
                    mean_rewards - conf_interval,
                    mean_rewards + conf_interval,
                    color=dim_colors[dim],
                    alpha=0.15,
                )

    fig.text(
        0.5, 0.06, "Environment Interactions", ha="center", va="center", fontsize=16
    )

    # --- CHANGE 2: Manually create a robust legend for the entire figure ---
    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=dim_colors[dim],
            linewidth=2.5,
            label=f"AE dataset: {dim // 10000}k",
        )
        for dim in dim_order
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.90),
        fontsize=12,
        title="Legend",
        title_fontsize=14,
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved unsmoothed publication plot to {output_path}")


if __name__ == "__main__":
    lr = 0.1
    pop = 10
    std = 0.3
    env = "reacher"
    results_root = Path(f"./optimization_results_{env}_lr_{lr}_stdev_{std}_pop_{pop}")

    print("Aggregating raw data...")
    results_df = aggregate_raw_results(results_root)

    if not results_df.empty:
        reward_types = results_df["reward_type"].unique()
        print(f"Found reward types: {reward_types}")

        for reward in reward_types:
            output_file = results_root / f"aggregated_plot_{reward}.png"
            plot_publication_grid_no_smoothing(
                results_df, reward_type=reward, output_path=output_file
            )
    else:
        print("❌ No data found to aggregate.")
