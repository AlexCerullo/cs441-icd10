#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=a100x2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=cs441_predgpu
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
# usage: sbatch slurm/predict_gpu.sbatch run1 run2 ...
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /u/alexcerullo/cs441_final/src
P=/u/alexcerullo/cs441_final/pmc
for r in "$@"; do python predict.py --run /u/alexcerullo/cs441_final/runs/$r --sets pmc_dev=$P/pmc_dev.jsonl pmc_test=$P/pmc_test.jsonl || echo "FAILED $r"; done
