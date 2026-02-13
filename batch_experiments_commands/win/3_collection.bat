@echo off
set SCRIPT_DIR=%~dp0
set "PROJECT_ROOT=%SCRIPT_DIR%..\"
set "PROJECT_ROOT=%PROJECT_ROOT%..\"

call "%PROJECT_ROOT%.venv\Scripts\activate.bat"

cd /d "%PROJECT_ROOT%"

REM Num_jobs is used to control the number of parallel workers used during evaluation. -3 means use all but 2 CPU cores.

python scripts\collect_trajectories.py --source_dir .\selected_policies\MountainCarContinuous-v0_small_10000_seed_0 --num_envs 128 --seed 0 --num_jobs -3
python scripts\collect_trajectories.py --source_dir .\selected_policies\MountainCarContinuous-v0_small_10000_seed_1 --num_envs 128 --seed 1 --num_jobs -3
python scripts\collect_trajectories.py --source_dir .\selected_policies\MountainCarContinuous-v0_small_10000_seed_2 --num_envs 128 --seed 2 --num_jobs -3