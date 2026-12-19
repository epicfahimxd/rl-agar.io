# agar-boss: train on the Tufts cluster

Every agent trains from zero, for 15 hours on 24 CPU cores. You don't need a GPU.

Replace `YOUR_UTLN` with your Tufts username in steps 1 and 2.

## The short way: one command on your Mac, in the project folder
```bash
./hpc/launch.sh quick    # 10-minute test
./hpc/launch.sh          # the real 15-hour training, 8 agents
./hpc/launch.sh results  # compare groups A and B when agents have finished
./hpc/launch.sh trial    # the trial with weaker models as opponents
```
It builds the zip, uploads it and starts the job. You log in once. Then run `./hpc/watch.sh` to follow it.
The steps below do the same by hand.

## 1. Upload (on your Mac, in the project folder)
```bash
echo 'export HPC_HOST=YOUR_UTLN@login-prod.pax.tufts.edu' >> ~/.zshrc && source ~/.zshrc
scp agar-boss.zip $HPC_HOST:
```

## 2. Try it for 10 minutes (on the cluster)
```bash
ssh YOUR_UTLN@login-prod.pax.tufts.edu
unzip -o agar-boss.zip && cd agar-boss
bash start.sh trial
```
The first job also installs the Python packages, which takes a few extra minutes. It worked if
every `hpc/logs/test_*.out` ends with `[stage] Time is up. Final model: checkpoints/latest.pt`.

## 3. Start the real training (on the cluster, in `agar-boss`)
```bash
bash start.sh
```
That is all: you can log out and it keeps running. It starts from zero, not from the trial's model.

It trains 8 agents side by side. Each one learns from 22 games at once on its own 24 cores, so it
asks for 192 cores. If agents stay in the queue, use fewer: `RUNS=4 CORES=10 bash start.sh`.

Every agent has its own number, which is never used again. The four from the first run are 1 to 4,
so the next ones are `agents_5` to `agents_12`. Quick tests are `test_1`, `test_2` and so on.

It is an A/B test. The first four agents are **group A** and train normally. The last four are
**group B**: from the medium level on, 30% of their games have real-game conditions, so the map edge
is not visible and actions arrive 1 or 2 decisions (83 to 167 ms) late. At the end, every agent plays
400 normal games and 400 with those conditions. `bash start.sh results` compares the groups.

Every 1M steps of a level, each agent saves a copy of itself. An agent reaching that point compares
itself with the copies the others saved there. If one from the best 25% was clearly better, it learns
partly from that copy's choices, so slower machines still get guided. Every agent keeps its own
model. `SHARE=0 bash start.sh` switches it off.

Results, in `agar-boss/runs/`:
- `agents_5`, `agents_6` and so on: each agent's models and training log. They are links to
  `job_<id>_5`, `_6`
- `pool_<id>_A/best.pt` and `pool_<id>_B/best.pt`: the best finished agent of each group, and `best.json` says which one it was

## Trial: earlier, weaker models as opponents
It can run next to the real training, whose jobs keep their own copy of the code:
```bash
bash trial.sh quick      # 10-minute test
bash trial.sh            # the real trial, 5 hours at most
bash trial.sh results    # compare the agents when they have finished
```
Four agents train from zero: 5M steps with 3 to 6 bots, then 15M with 6 to 12. For the two
odd numbers, half of the bots are four earlier models. The even ones meet only scripted bots. At the end each one plays 400 games against scripted bots and 400 with two models that none of
them trained against. It asks for another 96 cores; use `CORES=10 bash trial.sh` if it stays in the queue.

## 4. Watch it (on your Mac, in the project folder)
```bash
./hpc/watch.sh
```
It opens http://127.0.0.1:7860 with a tab for every job: its progress, the agent playing, and its
charts. "All runs" compares them. It updates once a minute. Ctrl+C stops watching, not the jobs.

## 5. Get the models (on your Mac, in the project folder)
```bash
./hpc/sync.sh --all
```
They are saved in `checkpoints/hpc_job_<id>/`. `latest.pt` is the newest. For one job only, add its
id: `./hpc/sync.sh --all 123456_1`.

## If something fails
- **"Invalid partition" or a module error:** run `sinfo` and `module avail python`, then change
  those lines at the top of `hpc/submit.sh`.
- **An error while installing:** run `rm -r .venv-hpc`, then start again.
- **Anything else:** the reason is at the end of the newest file in `hpc/logs/`.

## What it trains
| Stage | Steps | Bots |
|---|---|---|
| 1 easy | 10M | 3 to 6 |
| 2 medium | 30M | 6 to 12 |
| 3 normal | 60M | 10 to 20 |
| 4 self-play, repeats until time runs out | 10M each | 16 to 30, half of them earlier versions of the agent |

Options go in front, for example `BOSS_PRACTICE=0.1 bash start.sh`:
- `BOSS_PRACTICE` (0.3): share of games that start at the boss fight
- `EXPLORE` (0.003): exploration bonus after the easy level, which uses 0.01
- `HUNT_PRACTICE` (0): share that start with prey in splitting range. Not shown to help yet
- `LR` (0.0003): learning rate at the start of each stage, falling to 0 by its end
- `CONTINUE=model.pt`: continue from that model instead of starting from zero. `LR` is then 0.0001
