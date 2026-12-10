#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=cs441_suggest
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
# usage: sbatch slurm/suggest.sbatch <run> <note file> [more note files]
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /u/alexcerullo/cs441_final/src
run=$1; shift
for f in "$@"; do echo "### $f"; python suggest.py --run /u/alexcerullo/cs441_final/runs/$run --labels /u/alexcerullo/cs441_final/data/labels.json "$f"; done
