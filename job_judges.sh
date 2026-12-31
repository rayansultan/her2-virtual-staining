#!/bin/bash
#SBATCH -J mi_judge
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p a100q
#SBATCH -o logs/mi_judge.%j.out
#SBATCH -e logs/mi_judge.%j.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH -t 0-04:00

cd "$SLURM_SUBMIT_DIR"
source config.sh
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python train_judges.py --data_root "$DATA"
