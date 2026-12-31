#!/bin/bash
#SBATCH -J mi_gan
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p a100q
#SBATCH -o logs/mi_gan.%j.out
#SBATCH -e logs/mi_gan.%j.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:1
#SBATCH -t 0-12:00

cd "$SLURM_SUBMIT_DIR"
source config.sh
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
# usage: sbatch jobs/job_gan.sh m1      (or m2, m3, plus any extra option of train_gan.py)
METHOD=$1
shift
python train_gan.py --method "$METHOD" --data_root "$DATA" --epochs 100 "$@"
