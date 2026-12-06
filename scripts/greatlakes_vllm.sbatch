#!/bin/bash
# Optional open-weight judge on UMich Great Lakes. Edit --account to your UMRCP/advisor account.
# Submit: sbatch scripts/greatlakes_vllm.sbatch   (then add the qwen judge block in configs/full.yaml)
#SBATCH --job-name=metaaudit-qwen
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
module load python cuda || true
source ~/metaaudit-venv/bin/activate
mkdir -p logs
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --max-model-len 8192 --dtype auto &
until curl -s localhost:8000/v1/models >/dev/null; do sleep 10; done
python scripts/run_all.py --config configs/full_qwen.yaml
