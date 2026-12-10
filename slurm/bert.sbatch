#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=a100x2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=cs441_bert
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
# usage: sbatch -J cs441_<name> slurm/bert.sbatch <run name> <encoder dir name> [train_bert.py args]
set -euo pipefail
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /u/alexcerullo/cs441_final/src
case "$2" in
  roberta-pm) ENC=/u/alexcerullo/RoBERTa-base-PM-M3-Voc/RoBERTa-base-PM-M3-Voc-hf ;;
  *) ENC=/u/alexcerullo/cs441_final/models/$2 ;;
esac
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python train_bert.py --data /u/alexcerullo/cs441_final/data --out /u/alexcerullo/cs441_final/runs/$1 --encoder $ENC "${@:3}"
