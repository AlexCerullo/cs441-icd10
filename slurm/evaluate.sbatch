#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=cs441_eval
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
set -euo pipefail
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
cd /u/alexcerullo/cs441_final/src
B=/u/alexcerullo/cs441_final
python evaluate.py --runs $B/runs --data $B/data --pmc-dev $B/pmc/pmc_dev.jsonl --pmc-test $B/pmc/pmc_test.jsonl \
  --out $B/results.json --final "$@"
