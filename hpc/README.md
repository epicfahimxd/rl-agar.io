# HPC Training Setup

## One-time setup

1. **SSH into your HPC login node** and clone/upload the project:
   ```bash
   export HPC_HOST="yournetid@login.cluster.edu"  # add to ~/.zshrc
   ./hpc/sync.sh --push
   ```

2. **On HPC**, make the scripts executable:
   ```bash
   chmod +x hpc/submit.sh hpc/sync.sh
   mkdir -p hpc/logs checkpoints
   ```

3. **Edit `hpc/submit.sh`** — two lines to change for your cluster:
   ```bash
   #SBATCH --time=23:00:00        # max wall time (check your cluster's limit)
   #SBATCH --partition=cpu        # run: sinfo to see partition names
   module load python/3.11        # run: module avail python to see versions
   ```

## Running a training job

```bash
# On HPC:
sbatch hpc/submit.sh

# Monitor:
squeue -u $USER
tail -f hpc/logs/train_<jobid>.out
```

## Pulling results back to Mac

```bash
# On your Mac:
./hpc/sync.sh           # pull latest checkpoint only (fast)
./hpc/sync.sh --all     # pull everything
```

Then run eval locally:
```bash
source .venv/bin/activate
python3 autoloop.py --eval-only   # just evaluate, don't train
```

## Speed comparison

| Machine | Envs | Steps/sec | 10M steps |
|---|---|---|---|
| Mac (4 envs) | 4 | ~2,400 | ~70 min |
| HPC (32 envs) | 32 | ~19,000 | ~9 min |

## Chaining jobs (run back-to-back automatically)

```bash
# Submit job, then auto-resubmit when it finishes:
JOB=$(sbatch --parsable hpc/submit.sh)
sbatch --dependency=afterok:$JOB hpc/submit.sh
```
