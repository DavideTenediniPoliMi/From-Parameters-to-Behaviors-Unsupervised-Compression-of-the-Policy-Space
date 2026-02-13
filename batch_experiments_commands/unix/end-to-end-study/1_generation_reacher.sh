SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_ROOT=$( cd -- "$SCRIPT_DIR/../../.." &> /dev/null && pwd )

source "$PROJECT_ROOT/.venv/bin/activate"

cd "$PROJECT_ROOT"

# If the seed is the same then the policies will be the same.
# However, if the chunk size or num_envs is different the policies will be evaluated on different environments.
# The initial chunking is necessary to avoid memory issues when generating large numbers of large policies, and it can be adjusted as needed.
# Num_envs is used to control the batch size during evaluation, mainly used to batch policies on a GPU.
# Num_jobs is used to control the number of parallel workers used during evaluation. -3 means use all but 2 CPU cores.

python scripts/generate_policies.py --seed 0 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 1 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 2 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 3 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 4 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 5 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 6 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 7 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 8 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 
python scripts/generate_policies.py --seed 9 --param_range 2.5 --num_envs 250 --num_policies 100000 --chunk_size 10000 --num_jobs 10 --policy_shape medium_large 