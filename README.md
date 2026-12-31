# Virtual HER2 staining: three pix2pix variants and two HER2 readers (BLU 510E)

| File | What it does |
|---|---|
| `common.py` | reads the data, stain separation (colour deconvolution), PSNR/SSIM |
| `models.py` | U-Net generator, PatchGAN discriminators |
| `train_gan.py` | trains one method: `m1`, `m2` or `m3` |
| `classical.py` | HER2 reader with classical image processing + SVM |
| `train_judges.py` | trains the two readers on REAL IHC images |
| `evaluate.py` | final test: tables and figures |
| `check_setup.py` | checks libraries and data before the jobs |
| `config.sh`, `jobs/`, `submit_all.sh` | cluster settings and SLURM jobs |

## Data
The BCI dataset is not included; get it from its authors (Liu et al., arXiv:2204.11425).
Expected folders: `train/`, `val/`, `test/`, each with `HE/` and `IHC/`.
Set `DATA` in `config.sh` to the dataset folder, and `YOUR_ACCOUNT` in `jobs/*.sh` to your SLURM account.

## Run on UHeM (altay)

```bash
git clone <repository-url> her2
cd her2
source config.sh
mkdir -p ~/tmp
TMPDIR=~/tmp pip install --no-cache-dir scikit-learn scikit-image scipy matplotlib
python check_setup.py "$DATA"      # must end with: ALL READY
bash submit_all.sh
squeue -u YOUR_USERNAME
```

The evaluation starts by itself after the other four jobs succeed. If one of them fails,
the evaluation stays in the queue as `DependencyNeverSatisfied`: cancel it with `scancel`,
send the failed job again, then `sbatch jobs/job_eval.sh`.

Results: `results/table_quality.csv`, `results/table_diagnosis.csv`, `results/figures/`.

## Stopped job
Send the same command again, e.g. `sbatch jobs/job_gan.sh m3`. It continues from `last.pt`.

## Ablation (optional: which technique helped?)
```bash
sbatch jobs/job_gan.sh m2 --name m2_no_dab --set lambda_dab=0
sbatch jobs/job_gan.sh m3 --name m3_no_head --set class_head=false lambda_cls=0
sbatch jobs/job_eval.sh            # after they finish
```

## Optional: classify H&E directly, without a generated image
Copy `jobs/job_judges.sh`, add `--stain HE` to the last line, submit it, then run the evaluation again.
