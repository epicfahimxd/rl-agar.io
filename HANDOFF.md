# Handoff (Dec 16, 2026)

Use `checkpoints/latest.pt`. That is the best model.

| File | PPO updates | What it is |
|---|---|---|
| `checkpoints/latest.pt` | 39619 | Best. Local fine-tune on top of the cluster run, with the growth-reward changes. |
| `models/final.pt` | 39423 | Same lineage, one save earlier. |
| `checkpoints/hpc_final.pt` | 20537 | Tufts HPC job `8272797` after a full 10M sim steps. Older reward mix. Do not replace `latest.pt` with this. |

The cluster job finished. It ran on the `batch` partition (`hpc/submit.sh`), resumed from `models/final.pt`, self-play on, 8 envs. Step filenames like `step_9900032` are only the step count inside that job, not how trained the network is. Compare `total_updates` inside the checkpoint.

## Last real agar.io eval (`latest.pt`, Dec 16)

3 episodes, 5-minute cap each. All three survived the full window.

| Episode | Steps | Reported peak mass |
|---|---|---|
| 1 | 2400 | 2304 |
| 2 | 2400 | 6200 |
| 3 | 2400 | 2880 |

Reported mass is estimated from on-screen cell size (`r²/100`), not the bottom-left HUD score. Survival time is the number to trust. The HUD score is usually much lower.

## Run it

```bash
source .venv/bin/activate
python3 autoloop.py --eval-only --model checkpoints/latest.pt
# watch at http://127.0.0.1:7862

# keep training in sim only
python3 autoloop.py --force-self-play --train-only --model checkpoints/latest.pt
```

Tufts HPC: `export HPC_HOST=tufts-hpc`, then `./hpc/sync.sh` or `./hpc/sync.sh --push`, and `sbatch hpc/submit.sh` on the cluster.
