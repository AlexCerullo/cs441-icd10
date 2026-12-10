#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=cs441_predcpu
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
# usage: sbatch slurm/predict_cpu.sbatch run1 run2 ...
set -euo pipefail
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
cd /u/alexcerullo/cs441_final/src
P=/u/alexcerullo/cs441_final/pmc
for r in "$@"; do python predict.py --run /u/alexcerullo/cs441_final/runs/$r --sets pmc_dev=$P/pmc_dev.jsonl pmc_test=$P/pmc_test.jsonl; done
