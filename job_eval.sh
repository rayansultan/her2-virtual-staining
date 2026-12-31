#!/bin/bash
#SBATCH -J mi_eval
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p a100q
#SBATCH -o logs/mi_eval.%j.out
#SBATCH -e logs/mi_eval.%j.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH -t 0-02:00

cd "$SLURM_SUBMIT_DIR"
source config.sh
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python evaluate.py --data_root "$DATA"
