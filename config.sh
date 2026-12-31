# Paths and environment, used by every job. Change things only here.
DATA="/path/to/BCI_dataset"
module load ANACONDA/Anaconda3-2023.07-2-python-3.11
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jacl

# make sure the conda env python (with CUDA) is the one used inside jobs
export PATH="$HOME/.conda/envs/jacl/bin:$PATH"; hash -r
if [ -n "$SLURM_JOB_ID" ]; then
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "No CUDA in this job"; exit 1; }
fi
