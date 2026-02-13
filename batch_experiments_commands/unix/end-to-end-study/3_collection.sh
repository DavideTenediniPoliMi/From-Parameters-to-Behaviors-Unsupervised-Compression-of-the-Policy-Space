SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_ROOT=$( cd -- "$SCRIPT_DIR/../../.." &> /dev/null && pwd )

source "$PROJECT_ROOT/.venv/bin/activate"

cd "$PROJECT_ROOT"

# Num_jobs is used to control the number of parallel workers used during evaluation. -3 means use all but 2 CPU cores.

python scripts/collect_trajectories.py --source_dir ./selected_policies/MountainCarContinuous-v0_small_10000_seed_0 --num_envs 128 --seed 0 --num_jobs -3
python scripts/collect_trajectories.py --source_dir ./selected_policies/MountainCarContinuous-v0_small_10000_seed_1 --num_envs 128 --seed 1 --num_jobs -3
python scripts/collect_trajectories.py --source_dir ./selected_policies/MountainCarContinuous-v0_small_10000_seed_2 --num_envs 128 --seed 2 --num_jobs -3