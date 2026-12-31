#!/bin/bash
# Sends everything: judges + 3 methods run in parallel, then the evaluation runs by itself.
set -e
mkdir -p logs runs results
J=$(sbatch --parsable jobs/job_judges.sh)
A=$(sbatch --parsable jobs/job_gan.sh m1)
B=$(sbatch --parsable jobs/job_gan.sh m2)
C=$(sbatch --parsable jobs/job_gan.sh m3)
E=$(sbatch --parsable --dependency=afterok:$J:$A:$B:$C jobs/job_eval.sh)
echo "judges=$J  m1=$A  m2=$B  m3=$C  evaluation=$E"
