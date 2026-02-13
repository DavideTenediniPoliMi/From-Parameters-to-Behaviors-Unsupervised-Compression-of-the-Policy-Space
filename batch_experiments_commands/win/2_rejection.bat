@echo off
set SCRIPT_DIR=%~dp0
set "PROJECT_ROOT=%SCRIPT_DIR%..\"
set "PROJECT_ROOT=%PROJECT_ROOT%..\"

call "%PROJECT_ROOT%.venv\Scripts\activate.bat"

cd /d "%PROJECT_ROOT%"

REM Num_jobs is used to control the number of parallel workers used during evaluation. -3 means use all but 2 CPU cores.

REM Small Policies
REM 10k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_10000_seed_0    --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_10000_seed_1    --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_10000_seed_2    --k 15 --num_states 3000 --num_jobs -3
REM 50k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_50000_seed_3    --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_50000_seed_4    --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_50000_seed_5    --k 15 --num_states 3000 --num_jobs -3
REM 100k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_100000_seed_6   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_100000_seed_7   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_small_100000_seed_8   --k 15 --num_states 3000 --num_jobs -3

REM Medium Policies
REM 10k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_10000_seed_9   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_10000_seed_10  --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_10000_seed_11  --k 15 --num_states 3000 --num_jobs -3
REM 50k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_50000_seed_12  --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_50000_seed_13  --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_50000_seed_14  --k 15 --num_states 3000 --num_jobs -3
REM 100k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_100000_seed_15 --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_100000_seed_16 --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_medium_100000_seed_17 --k 15 --num_states 3000 --num_jobs -3

REM Large Policies
REM 10k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_10000_seed_18   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_10000_seed_19   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_10000_seed_20   --k 15 --num_states 3000 --num_jobs -3
REM 50k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_50000_seed_21   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_50000_seed_22   --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_50000_seed_23   --k 15 --num_states 3000 --num_jobs -3
REM 100k
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_100000_seed_24  --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_100000_seed_25  --k 15 --num_states 3000 --num_jobs -3
python scripts\rejection_sampling.py --source_dir .\generated_policies\MountainCarContinuous-v0_large_100000_seed_26  --k 15 --num_states 3000 --num_jobs -3