#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --job-name=cs441_tfidf
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
# usage: sbatch slurm/tfidf.sbatch tfidf_full_bi --view full --ngram 2
set -euo pipefail
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
cd /u/alexcerullo/cs441_final/src
python train_tfidf.py --data /u/alexcerullo/cs441_final/data --out /u/alexcerullo/cs441_final/runs/$1 "${@:2}"
