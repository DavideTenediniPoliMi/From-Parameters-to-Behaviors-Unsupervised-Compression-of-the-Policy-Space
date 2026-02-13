@echo off
set SCRIPT_DIR=%~dp0
set "PROJECT_ROOT=%SCRIPT_DIR%..\"
set "PROJECT_ROOT=%PROJECT_ROOT%..\"

call "%PROJECT_ROOT%.venv\Scripts\activate.bat"

cd /d "%PROJECT_ROOT%"

REM If the seed is the same then the policies will be the same.
REM However, if the chunk size or num_envs is different, the policies will be evaluated on different environments.
REM The initial chunking is necessary to avoid memory issues when generating large numbers of large policies, and it can be adjusted as needed.
REM Num_envs is used to control the batch size during evaluation, mainly used to batch policies on a GPU.
REM Num_jobs is used to control the number of parallel workers used during evaluation. -3 means use all but 2 CPU cores.

REM Small Policies
REM 10k
python .\scripts\generate_policies.py --policy_shape  small --num_policies  10000 --chunk_size 10000 --seed  0 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies  10000 --chunk_size 10000 --seed  1 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies  10000 --chunk_size 10000 --seed  2 --num_envs 128 --num_jobs -3
REM 50k
python .\scripts\generate_policies.py --policy_shape  small --num_policies  50000 --chunk_size 50000 --seed  3 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies  50000 --chunk_size 50000 --seed  4 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies  50000 --chunk_size 50000 --seed  5 --num_envs 128 --num_jobs -3
REM 100k
python .\scripts\generate_policies.py --policy_shape  small --num_policies 100000 --chunk_size 50000 --seed  6 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies 100000 --chunk_size 50000 --seed  7 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  small --num_policies 100000 --chunk_size 50000 --seed  8 --num_envs 128 --num_jobs -3

REM Medium Policies
REM 10k
python .\scripts\generate_policies.py --policy_shape medium --num_policies  10000 --chunk_size 10000 --seed  9 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies  10000 --chunk_size 10000 --seed 10 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies  10000 --chunk_size 10000 --seed 11 --num_envs 128 --num_jobs -3
REM 50k
python .\scripts\generate_policies.py --policy_shape medium --num_policies  50000 --chunk_size 10000 --seed 12 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies  50000 --chunk_size 10000 --seed 13 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies  50000 --chunk_size 10000 --seed 14 --num_envs 128 --num_jobs -3
REM 100k
python .\scripts\generate_policies.py --policy_shape medium --num_policies 100000 --chunk_size 10000 --seed 15 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies 100000 --chunk_size 10000 --seed 16 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape medium --num_policies 100000 --chunk_size 10000 --seed 17 --num_envs 128 --num_jobs -3

REM Large Policies
REM 10k
python .\scripts\generate_policies.py --policy_shape  large --num_policies  10000 --chunk_size  2500 --seed 19 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies  10000 --chunk_size  2500 --seed 18 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies  10000 --chunk_size  2500 --seed 20 --num_envs 128 --num_jobs -3
REM 50k
python .\scripts\generate_policies.py --policy_shape  large --num_policies  50000 --chunk_size  2500 --seed 21 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies  50000 --chunk_size  2500 --seed 22 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies  50000 --chunk_size  2500 --seed 23 --num_envs 128 --num_jobs -3
REM 100k
python .\scripts\generate_policies.py --policy_shape  large --num_policies 100000 --chunk_size  2500 --seed 24 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies 100000 --chunk_size  2500 --seed 25 --num_envs 128 --num_jobs -3
python .\scripts\generate_policies.py --policy_shape  large --num_policies 100000 --chunk_size  2500 --seed 26 --num_envs 128 --num_jobs -3