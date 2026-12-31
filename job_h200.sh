#!/bin/bash
#SBATCH -J mi_h200
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p h200q
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 03:00:00
#SBATCH -o logs/mi_h200.%j.out
#SBATCH -e logs/mi_h200.%j.err

cd "$SLURM_SUBMIT_DIR"
source config.sh
export OMP_NUM_THREADS=8
R=runs_h200
mkdir -p $R

# stop at once if the GPU does not work with our PyTorch
nvidia-smi -L
python -c "import torch; x=torch.randn(8,3,256,256).cuda(); torch.nn.Conv2d(3,64,4).cuda()(x).sum().backward(); print('GPU OK')" || exit 1

# one training per GPU (they share GPUs if the node has fewer than 4)
NG=$(nvidia-smi -L | wc -l)
CUDA_VISIBLE_DEVICES=$((0 % NG)) python train_judges.py --data_root "$DATA" --out $R/judges --workers 8 > logs/h200_judges.txt 2>&1 &
i=1
for M in m1 m2 m3; do
  CUDA_VISIBLE_DEVICES=$((i % NG)) python train_gan.py --method $M --data_root "$DATA" --out $R --epochs 100 --workers 8 > logs/h200_$M.txt 2>&1 &
  i=$((i + 1))
done
wait

ls $R/judges $R/*/final.pt
python evaluate.py --data_root "$DATA" --runs $R --out results_h200
