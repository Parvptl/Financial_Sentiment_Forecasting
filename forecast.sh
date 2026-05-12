#!/bin/bash
#SBATCH --job-name=forecast
#SBATCH --output=forecast.out
#SBATCH --error=forecast.err
#SBATCH --partition=gpu03
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00

echo "=============================="
echo "STARTING FORECAST PIPELINE"
hostname
date
echo "=============================="

source /home/apps/anaconda/anaconda3/bin/activate
conda activate sentfin

cd ~/OELP_Regession

python scripts/run_forecast_experiments.py

echo "=============================="
echo "JOB FINISHED"
date
echo "=============================="
