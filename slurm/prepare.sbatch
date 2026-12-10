#!/usr/bin/env bash
#SBATCH --account=acnp
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --job-name=cs441_prepare
#SBATCH --output=/u/alexcerullo/cs441_final/logs/%x-%j.out
set -euo pipefail
source /projects/acnp/alexcerullo/ng_bundle/testenv/bin/activate
cd /u/alexcerullo/cs441_final/src
R=${MIMIC_ROOT:?set MIMIC_ROOT to the folder with the raw MIMIC-IV files}
python prepare_mimic.py --raw $R/raw --dicd $R/physionet.org/files/mimiciv/2.2/hosp/d_icd_diagnoses.csv.gz --out /u/alexcerullo/cs441_final/data
