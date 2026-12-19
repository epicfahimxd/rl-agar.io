# CellMaxing decision log

Newest entries go at the bottom of each section. A reason is listed only where Tom gave one or a test showed it.

## Decisions

### Dec 16, 2026

1. **Took over training** from the previous maintainer. Fahim's weights are kept separately in `checkpoints/fahin_weights/`.
2. **Movement is continuous, not step-based.** Blobs are always moving and an action only changes direction.
   - Why: the stepping was visible in the simulation view.
   - First version used one constant speed for every size. Replaced by decision 3.
3. **Simulator physics match the real game**, measured from a 69 s recording of real Agar.io.
   - Bigger blobs are slower. Split launch, ~30 s merge delay, sliding along walls, viruses, pellet density and opponent sizes follow the recording.
   - Not measured: eject launch speed, virus bursting (standard game rule), bot behaviour.
   - Side effect: much harder. Fahim's `latest.pt` died in 10 of 12 test games.
4. **Fixed the `dones` bug in PPO.** The death penalty now reaches the moves that led to the death.
5. **Fixed the difficulty picker** in `autoloop.py`: easier when the agent is dying, harder when it does well. It used to do the opposite.
6. **Train from scratch** instead of fine-tuning Fahim's model, starting with 3 bots and more exploration (entropy 0.01).
7. **10-hour cluster run: on hold.** The scripts are written (`hpc/stages.sh`, `hpc/watch.sh`) but nothing has been submitted.
8. **Training opens a live view** showing what the agent sees, its chance of each action, and the training stats.
9. **First run labelled Trial 1** and compared with Fahim's models (below).
10. **Direction reward, to stop circling and encourage exploring.** The 16 zones around the current heading, 8 per side: inner front (0-45° off) +0.004, outer front 0, outer back -0.001, inner back (135-180°) -0.004.
    - Smoothed: each heading is compared with the last 5 s of headings and averaged. Any circle that takes up to ~10 s scores below zero.
    - The zone layout is mine. Claude chose the strengths and the 5 s window.
    - Also added by Claude: the policy now sees its own recent direction (4 new inputs, 144 total), the reward fades out near a threat, and pushing into a wall earns nothing.
    - Replaces the old -0.003 reversal penalty.
    - Why: Trials 1 and 2 changed heading almost at random 12 times a second, and made a full lap in about a quarter of 10 s windows.

11. **Every notable change also goes on the simulation board** (`viewer.py`), not just in the code.
12. **Sampling starts more even, then hands over to the learned choice.** Half of every choice is spread evenly over all 18 actions at the start, falling in a straight line to none by halfway through training. Claude chose the 50% and the halfway point (`--even-start`, `--even-until`).
13. **Sight matches what a player sees:** the full 16:9 screen, widening as the blob grows, instead of a fixed 800-unit circle.
    - Includes opponents that only partly show, and a count of all pellets on screen in each of 16 directions.
    - Claude added the pellet counts and the zoom level as inputs (161 in total).
14. **Reward changes to train a more aggressive bot** (made by Tom): eating a cell 0.8 to 1.5, chasing prey 0.04 to 0.08.
    - Also: survival 0.0005 to 0.0015 per decision, direction window 60 to 100 decisions (5 s to about 8 s). No reason given for these two.
15. **Final boss.** Appears when the agent has eaten 60% of the bots that started the game. Really large, not very predatory, and about 90% beatable once every bot and a fitting number of pellets are eaten.
    - "90%" is set as: 90% of such runs are heavy enough to eat it straight away. Its mass is 0.86 of (10 + all starting bots + 400 pellets).
    - Claude chose: beating it wins the game (+5 reward), it ignores the bots, it lunges for at most 3 s, and the game gets 120 s longer when it appears.
    - Claude added a floor: it is always at least 1.25x the agent's mass when it appears, because bots fatten up during play.
    - Claude added boss practice: a share of games that start at the boss fight (`--boss-practice`).
16. **Dropout that keeps 80% of the network** (`--dropout 0.2`, now the default). It is only on while learning.
17. **Dropout off again**, replacing decision 16. `--dropout 0.2` still turns it on.
    - The short test showed no benefit from it.
18. **Practice fight rebuilt, with a large reward for winning.**
    - Claude chose the size: 25, up from 5, for beating the boss in practice or in a real game.
    - Claude chose the difficulty range: each practice fight runs from easy (boss 8x lighter and close) to the full fight, with more easy ones, and lasts 150 s.
    - Claude chose to raise the cluster job's practice share from 10% to 30%, as in the test.
19. **Split penalty, refunded with a bonus of 2x the penalty** if one of its pieces eats an opponent within 1 s.
    - Claude set the penalty to 0.2 after the test below. 0.05 did not stop the splitting.
20. **Boss appears after 40% of the starting bots**, down from 60%. Rounded to the nearest bot: 1 of 3, 4 of 10.
21. **More bots, and livelier ones, in every level**, to be closer to real games.
    - Claude's design: each game draws its number of bots from the level's range, bots arrive and leave off screen every 8 to 25 s, and each bot has its own style (caution, chase range, split attacks, reaction time).
    - Claude chose the ranges: 3-6, 6-12, 10-20, then 16-30 in self-play. Starting in big crowds gave weaker agents.
22. **Bigger bonus for splits that lead to a kill:** 5x the penalty, up from 2x. Not effective yet, see the test below.
23. **Boss sized on only the bots the agent has to eat**, not every starting bot. This replaces the size in decision 15.
    - Claude chose to count the smallest ones it needs. It is still at least 1.25x the agent's mass when it appears.
    - Boss practice now matches a real fight: the other bots are still around (tiny in easy fights), and the agent has to grow before it can win at full difficulty.
24. **Reward tuning, for a more aggressive bot that avoids dying** (made by Tom, Dec 17):
    - Death: base penalty 5 to 8. The part meant for lost mass is 1.3x, which adds only about 0.1 because mass is already 0 there.
    - Eating a cell 1.5 to 1.6. Chasing prey 0.08 to 0.1.
    - Growth 1.5 to 2, and danger mutes it more (0.6 to 0.8). Largest danger penalty 1.8 to 2.0 per decision.
    - Corner penalty 0.06 to 0.1 (0.3 was set for a few minutes; it could have made dying cheaper than staying cornered). Moving away from food can cost twice as much (limit -0.5 to -1).
25. **First 2M steps on the Mac, the rest on the cluster.** The cluster job continues from the Mac's model (`start.pt` in the zip).
26. **Cluster job uses 24 CPU cores**, up from 10: 22 games in parallel.
    - Claude's choice: each learning step still uses about 4,096 decisions, so only the speed changes.
27. **Several cluster runs at once, each with its own dashboard tab** showing its progress, live game and charts. "All runs" compares them.
    - Start 4 with `NAME=main sbatch --array=1-4 hpc/submit.sh`.
28. **Cluster learning rate 0.0001**, down from 0.0003, when continuing from the Mac's model. Each stage starts there and falls to 0.
    - Why: 0.0003 made the model worse in the test below, and 0.0001 did not.
29. **Dashboard runs several trainings:** a live wall of every game, starting and stopping runs on the Mac or Tufts, and a leaderboard where each run's newest model plays the same games.
    - Parallel games inside one run train one model together. Separate runs stay separate models.
30. **Cluster job runs for 15 hours**, up from 10, with far more steps. Tom's aim: agar.io usually needs 50M to 500M+ steps, so up to 400M or whatever fits.
    - Claude's sizing: levels of 10M (2M of it on the Mac), 30M and 60M, then 10M self-play rounds until time runs out. About 200M steps per run at the Mac's measured speed. The cluster's speed is not known yet.
    - 400M in one run would need about 7,400 steps/s for the whole 15 hours. Four runs at once pass 400M in total, but as separate models.
31. **The best 25% of parallel agents guide the others, checked every 1M steps.** No agent is restarted or overwritten.
    - Claude's design: an agent outside the top 25% picks a clearly better one from it, better ones more often. On a random 25% of its samples it also learns from that guide's choices, and the pull fades to 0 by the next check. Needs at least 4 agents.
    - Claude chose the strength (0.1). Whether guiding improves play is untested.
32. **Keep the best agent.** When an agent finishes it plays 400 fixed games with 16-30 bots, and the best finished one is kept as `runs/pool_<id>/best.pt`.
33. **One command starts the cluster job:** `bash start.sh`. Claude chose 4 agents, each with 22 games on 24 cores.

34. **Sizes are compared piece by piece after a split.** Tom spotted that the total was used even when the agent was in smaller pieces.
    - Eating itself was already judged per cell. What was wrong: the agent's inputs, the danger, escape and chase rewards, and the screen colors.
    - Now a cell is a threat if it can eat the smallest piece and prey if the biggest piece can eat it. It can be both. Danger and escape count by the share of mass at risk (Claude's choice).
    - Nothing changes while the agent is in one piece, so trained models stay valid. Cluster run 8391981 keeps the old rules until it ends.
35. **Trial: weaker models as opponents** (`bash trial.sh`, not started yet). Four agents train from zero with the new size rules: 5M steps with 3-6 bots, then 15M with 6-12.
    - `agents_1` and `agents_3`: half the bots are weaker models (cluster agents 1 and 3, Mac 0.5M and 1M). `agents_2` and `agents_4`: scripted bots only.
    - Final test: 400 games with scripted bots, 400 with two models nobody trained against. No guiding between agents, so the two groups stay separate.
36. **New runs label their agents `agents_1`, `agents_2` and so on**, not by job ID.
37. **Cluster training starts from zero**, both the trial and the main job, not from the Mac's model. Replaces decision 25 for new runs; run 8391981 did continue from the Mac's model.
    - The learning rate is then 0.0003 and the first level 10M steps. `CONTINUE=model.pt` still continues from a model, at 0.0001.
    - The trial's opponents are still trained models, so they are stronger than a beginner at first.
38. **Less exploration, more hunting, bigger boss prize** (new cluster jobs, including the opponent trial).
    - Exploration bonus 0.003 after the easy level (was 0.01 in medium, 0.005 in normal). The easy level keeps 0.01, because a beginner still has to explore (Claude's choice).
    - Eating a cell pays 2.0 (was 1.6). Beating the boss pays 40 (was 25). Claude chose both numbers.
39. **Boss practice aims for 55% wins.** Difficulty goes up a little after each win and down after each loss, shared by all 22 games of an agent and kept from level to level.
    - Win rate now says little about progress, so the difficulty is logged and charted too.
    - An untrained agent wins 32 to 42% even at the easiest setting, so it starts below 55%.
40. **Guiding uses saved copies.** Every agent saves a copy at each 1M-step point of a level and compares itself with the others' copies from that same point, so slower machines get guided too. Two agents are enough (was four). The opponent trial still has no guiding.
41. **One command on the Mac starts the cluster job:** `./hpc/launch.sh` (also `quick` and `trial`).
42. **8 agents with 22 games each** is the normal cluster job (was 4 agents), on 24 cores per agent, 192 in all. 44 games per agent was considered and dropped.
43. **Every agent has its own permanent number**, such as `agents_7`, used in the dashboard, split screen, public page, logs and results. It is never reused. Replaces the numbering in decision 36.
    - The agents of run 8391981 are `agents_1` to `agents_4`, so the next ones start at 5. Quick tests are `test_1` and so on.
    - In the opponent trial, odd numbers meet weaker models and even ones scripted bots.
44. **The 8 agents are an A/B test, 4 against 4.** Group A (the first four numbers) trains normally. Group B has real-game conditions in 30% of its games from the medium level on.
    - Real-game conditions: the map edge is not visible, and actions arrive 1 or 2 decisions (83 to 167 ms) late. The real game never tells the agent where the edge is. The delay is a guess, not measured.
    - Guiding stays inside each group. The charts and scores leave those games out, so the groups' curves can be compared.
    - At the end every agent plays 400 normal games and 400 with real-game conditions. `./hpc/launch.sh results` compares the groups.
    - Claude's reading of Tom's message: the A/B is about simulating the real environment, not about weaker opponents, which stay a separate trial.
45. **Continue the best 4 agents for 70M more steps as new agents**: agents_13 from agents_2, 14 from 3, 15 from 5, 16 from 9 (cluster job 8475896). `./hpc/launch.sh continue` starts it.
    - No easy levels again: 15M steps with 10-20 bots, then 55M with 16-30. Big crowds were every agent's weakest setting in the head-to-head.
    - Boss practice 10% of games (was 30%): bosses appeared in only 14 of 4,800 eval games.
    - Learning rate 0.0001. No guiding between the four. agents_16 keeps group B's 30% real-game games.
    - 30% of the bots play as earlier trained agents: the finished agents_1 to 5 and 7 to 10 (agents_6 left out), plus the newest copies of agents_13 to 16, shared and reloaded every 5M steps.
    - Each pool's `best.pt` is kept as `best_copy.pt`, on the cluster and in `checkpoints/hpc_pool_*/`.

## Changes

Newest first. The board's "Recent changes" list shows the top six lines of this section.

- Dec 18: Continued agents train against earlier agents and each other: 30% of bots play as them, refreshed every 5M steps
- Dec 17: The public live page shows bosses beaten/spawned next to the boss practice win rate
- Dec 17: The public live page lists every agent, training, queued or ended, with its stats and charts
- Dec 17: The 8 agents are an A/B test: 4 train normally, 4 also practise with late actions and no visible map edge
- Dec 17: The cluster job trains 8 agents, 22 games each (was 4 agents)
- Dec 17: Every agent has a permanent number, agents_1 and up, that is never reused
- Dec 17: `./hpc/launch.sh` builds, uploads and starts the cluster job in one go
- Dec 17: Slower agents are guided by copies the better ones saved at the same step
- Dec 17: Boss practice adjusts its difficulty to about 55% wins, and beating the boss pays 40 (was 25)
- Dec 17: Eating a cell pays 2.0 (was 1.6), and exploration drops to 0.003 after the easy level
- Dec 17: New cluster training starts from zero, not from the Mac's model
- Dec 17: After a split, sizes are compared piece by piece in the agent's inputs, rewards and colors (was total mass). Grey cells are about the agent's size
- Dec 17: Ready to run: a trial with weaker models as opponents (`trial.sh`)
- Dec 17: New runs label their agents agents_1, agents_2 and so on
- Dec 17: Temporary public page, https://agar-live.vercel.app: each agent's newest model plays there with its stats, about a minute late. `live_push.py` on the Mac feeds it; the page is in `live_page/`
- Dec 17: The split screen and the public page show the policy as a soft glow around the agent that bulges towards where it wants to go
- Dec 17: Split screen (`split.py`): the cluster agents play side by side with stats and policy shape
- Dec 17: Fixed cluster agents showing as stopped in the dashboard (`hpc/watch.sh` read the wrong Slurm field)
- Dec 17: Parallel agents: the best 25% guide the others every 1M steps, and the best finished agent is kept
- Dec 17: Cluster job is 15 hours with longer levels, about 200M steps per run (was 10 hours)
- Dec 17: Dashboard can start, stop and rank runs, and shows all their games on one live wall
- Dec 17: Cluster learning rate is 0.0001 (was 0.0003), so continuing no longer undoes what was learned
- Dec 17: Dashboard has a tab per cluster run, with its live game; several runs can train at once
- Dec 17: Cluster training runs 22 games in parallel on 24 cores (was 8 on 10)
- Dec 17: The boss is much smaller: sized on the bots the agent has to eat. Practice fights match real ones
- Dec 17: Reward tuning: growth 2, eating 1.6, chasing 0.1, dying 8 (was 5), corners 0.1, more danger
- Dec 17: Livelier crowds: the number of bots varies per game, they come and go, and each has its own style
- Dec 17: The boss appears after 40% of the starting bots, was 60%
- Dec 17: A kill within 1 s of splitting pays 1.0 on top of the refund, was 0.4
- Dec 17: Splitting costs 0.2. A kill within 1 s refunds it and pays 0.4 more
- Dec 17: Boss practice runs from easy to full difficulty, and beating the boss pays 25 (was 5)
- Dec 16: Dropout is off again. It stays available as `--dropout`
- Dec 16: Dropout: 20% of each hidden layer is switched off while learning, never while playing
- Dec 16: Cluster training runs its 8 games in parallel, about 3.5x faster (`--async-envs`)
- Dec 16: Cluster job's charts show in the dashboard, opened by `hpc/watch.sh`; `hpc/sync.sh` pulls its models
- Dec 16: Final boss: appears after 60% of the bots are eaten, and beating it wins the game
- Dec 16: Boss practice: some training games can start right at the boss fight
- Dec 16: Sight now matches a player's screen and widens as the blob grows. Older models keep their old circle
- Dec 16: Sampling starts half even and is fully learned by halfway through training
- Dec 16: More aggressive rewards: eating 1.5, chasing 0.08, survival 0.0015. Direction window is now 8 s
- Dec 16: Optional game speed: `AGAR_SPEED=1.5` makes everything in the simulator 1.5x faster
- Dec 16: Dashboard compares runs side by side, and shows which are training, finished or stopped
- Dec 16: Training now logs real peak mass and cells eaten; the old mass chart was showing reward
- Dec 16: Board shows the direction reward: 16 zones around the blob, its path, and the map visited
- Dec 16: Direction reward added: holding a course pays, circling costs
- Dec 16: The policy now sees its own recent direction (4 new inputs)
- Dec 16: Old reversal penalty removed, replaced by the direction reward
- Dec 16: Training opens this board automatically, with decision and training panels
- Dec 16: Difficulty picker fixed: easier when the agent is dying, harder when it does well
- Dec 16: PPO fix: the death penalty now reaches the moves that led to it
- Dec 16: Physics matched to the real game: speed, splits, merging, viruses, pellets

## Runs

| Run | Settings | Status |
|---|---|---|
| Trial 1 | From scratch, 3 bots, entropy 0.01, 2M steps, 19 min | Done. Saved in `checkpoints/trial_01/` |
| Trial 2 (was Run 2) | Same settings as Trial 1 | Done. Saved in `checkpoints/trial_02/`. The Mac slept 18:15 to 20:25, so its sps reads wrong |
| Run 3 | 5 bots, entropy 0.01, 2M steps, with the direction reward, started 21:39 | Stopped at about 750,000 of 2M steps (21:50) |
| Direction test | Same settings, 2M steps each: 3 runs with the direction reward, 2 at 3x strength, 1 with the old reward | Done. Saved in `checkpoints/direction_test/` |
| Speed test | From scratch, 3 bots, entropy 0.01, code as of Dec 16 night (boss, wider sight, aggressive rewards). 3 runs at 1.5x game speed (1.33M steps, 2,000 per game) and 3 at 1x (2M steps, 3,000 per game), so both cover the same game time | Stopped early by Tom at 22:50, before any run finished. Models so far saved in `checkpoints/speed_test/` |
| Boss dry run | From scratch, 3 bots, 2M steps, boss practice 10% and 30%, one run each, no dropout | Done. Saved in `checkpoints/boss_dry_run/` |
| Cluster rehearsal | `agar-boss.zip` (sha1 84058f63) on the Mac through `submit.sh`, stages shrunk to 1/20 | Passed: install, self-test, every stage, self-play, stop and save on time. Not run on the cluster |
| Cluster rehearsal 2 | `agar-boss.zip` (sha1 76efcf6c) on the Mac through `submit.sh`, stages shrunk to 1/20 | Passed: install, self-test, stages 1-3, 8 self-play rounds, final save. Not run on the Tufts cluster. The trained models were not tested for wins |
| Cluster rehearsal 3 | `agar-boss.zip` (sha1 578acfdf) on the Mac: two array jobs started together, 22 and 8 games, stages shrunk to 3%, continuing from the 2M model. `flock`, `module` and `timeout` were stand-ins | Passed: only one job installed, separate folders, all stages, self-play, stop and save on time. Peak mass over 100 games per crowd (3-6 / 6-12 / 10-20 bots): start 165/112/69, the two jobs 198/159/93 and 180/124/91. No boss wins. Later zips add longer stages and shared runs, which this did not cover |
| Local 2M | From scratch, 3-6 bots, entropy 0.01, 2M steps, boss practice 30%, with decisions 23 and 24. Started Dec 17, 10:38 | Done. Saved in `checkpoints/local_2M/`. Peak mass 174 with 3-6 bots, 119 with 6-12; nearest-food rule 131 and 140, but the model survives 3-4x longer |
| Cluster start script | `agar-boss.zip` (sha1 d4d1209b) on the Mac: `bash start.sh trial` with a pretend queue, 4 agents, about 90 s of training each | Passed: start, training, stop on time, best agent kept. Guiding was seen working in a separate 4-agent run. Not run on the Tufts cluster |
| Cluster job 8391981 | 4 agents on Tufts, 15 h, 22 games each, from the Local 2M model, guiding on. Started Dec 17, 13:09 | Training. 2,000 to 3,400 steps/s per agent. Guiding fades out early, because the agents' speeds differ too much to be compared |

## Results

### Trial 1 vs. Fahim's models (60 identical games per setting, 3,000-step limit)

Average peak mass / average steps survived / games survived to the limit:

| Model | 3 bots | 10 bots | Original simulator |
|---|---|---|---|
| Trial 1 | 211 / 1,799 / 17 | 106 / 1,082 / 0 | 68 / 2,821 / 54 |
| Fahim `latest.pt` | 84 / 2,208 / 20 | 66 / 924 / 0 | 155 / 2,871 / 56 |
| Fahim `hpc_final.pt` | 156 / 1,419 / 7 | 61 / 596 / 0 | 182 / 2,853 / 52 |
| Nearest-food rule | 226 / 725 / 4 | 97 / 320 / 0 | 153 / 2,221 / 44 |
| Random movement | 17 / 408 / 0 | 14 / 157 / 0 | 24 / 1,947 / 30 |

- Trial 1 grows more than both of Fahim's models on the new physics, and less on the simulator they were trained on.
- It has not clearly beaten the nearest-food rule on mass, but survives much longer.
- It splits on about 10% of its decisions and rarely eats another cell (0.27 per game with 3 bots).
- Only one training run, so some of this could be luck. Raw data: `checkpoints/trial_01/eval.json`.
- The real-game scores in `HANDOFF.md` are not used: one such eval was scored while sitting on the main menu.

### Direction reward (2M steps per run, 48 identical games per model and setting)

| | Old reward (3 runs) | Direction reward (3 runs) | 3x strength (2 runs) |
|---|---|---|---|
| 10 s windows with a full lap, 3 bots | 22% | 17% | 9% |
| Map tiles visited per 50 s, 3 bots | 35 | 44 | 55 |
| Peak mass, 3 bots | 224 | 283 | 254 |
| Steps survived, 3 bots | 2,033 | 2,030 | 1,925 |
| 10 s windows with a full lap, 10 bots | 23% | 17% | 13% |
| Map tiles visited per 50 s, 10 bots | 38 | 45 | 52 |
| Peak mass, 10 bots | 86 | 106 | 99 |
| Steps survived, 10 bots | 858 | 981 | 899 |

- Less circling and more exploring, stronger at 3x. Every run with the direction reward covered more ground than every run without it.
- Mass looks better too, but runs differ a lot (203-254 old, 252-331 new with 3 bots), so that is not certain.
- The test changed three things together: the reward, the 4 heading inputs, and removing the old reversal penalty.

### Final boss (scripted player that never splits, 300 practice fights per setting)

| | 3 bots | 5 bots | 10 bots |
|---|---|---|---|
| Heavy enough to eat it at the start | 77% | 82% | 98% |
| Wins | 100% | 100% | 100% |
| Wins when 20% of its moves are random | 99% | 98% | 99% |

- Practice fights vary the pellets eaten from 200 to 600, so fewer than 90% start heavy enough.
- In full 3-bot games the boss was bigger than the player in all 149 appearances. The player then beat it in 17 of 29, or 93 of 120 when it started the game at mass 400.
- Mass alone can't make it a true 90% fight: a patient player just eats until it is big enough. At 0.97 instead of 0.86 it won 89%, but nearly all losses were running out of time.

### Boss dry run: the agent does not beat the boss yet

| | 10% practice | 30% practice |
|---|---|---|
| Peak mass in normal games | 185 | 235 |
| Normal games that reached the boss (last 100) | 0 | 0 |
| Test fights won, out of 60 | 0 | 0 |
| Same fights with splitting blocked | 17% | 10% |

- Why: it splits about 22 times per fight, the first time within about a second, so no piece is big enough to eat the boss. Pieces need 30 s or more to merge.
- With splitting blocked, most games are then broken up by a virus.

### New practice fight and split penalty (3 bots, 30% practice, 1M steps from scratch, 2 runs each)

Test fights won out of 40 at each difficulty, then 40 normal games:

| Split penalty | Easiest | Middle | Full fight | Peak mass in normal games | Splits per game in training |
|---|---|---|---|---|---|
| 0 | 18%, 25% | 0%, 0% | 0%, 0% | 177, 163 | 10.3, 6.5 |
| 0.05 | 12%, 38% | 0%, 8% | 0%, 0% | 138, 185 | 7.3, 8.7 |
| **0.2 (chosen)** | 52%, 55% | 40%, 30% | 15%, 25% | 236, 254 | 1.4, 1.3 |

- No run reached the boss in a normal game, so it has only been beaten in practice.
- Almost no splits led to a kill in any run, so the bonus has hardly been paid yet.
- A first version that started easy fights at 1.6x the boss's mass failed: 0% practice wins in all 4 runs. One early split was enough to lose.

### Getting the agent to attack by splitting: nothing has worked yet (1M steps from scratch, 2 runs each)

- **Bonus of 2x, 5x, 10x and 20x the penalty** (6 bots): 0 to 0.9% of splits led to a kill at every size.
- **Hunting practice** (20% of games start with prey in splitting range, `--hunt-practice`): its hit rate ended at 1 to 4%. A scripted hunter hits 65%. Off by default.
- **Removing PPO's 0.2 limit on value changes:** worse in all 4 runs, peak mass 33 to 42 against 77 to 108. Not used.
- **Starting crowd:** agents trained with 3 bots played crowds of 6-12 as well as agents trained in them, or better.
- The boss never appeared in a normal game in any of these runs.

### Boss size with the 40% trigger (scripted player that never splits, 40 normal games per crowd)

| Bots | Reached the boss | Won | Median player mass then | Median boss mass |
|---|---|---|---|---|
| 3-6 | 9 | 2 | 507 | 3,007 |
| 6-12 | 5 | 1 | 3,315 | 4,415 |
| 10-20 | 1 | 0 | 7,545 | 9,431 |
| 16-30 | 0 | - | - | - |

- The boss was still sized as if every bot had been eaten. Changed in decision 23.

### Boss size options (same scripted player, 60 identical normal games per crowd)

| Boss sized on | 3-6 bots: fights won | 6-12 bots: fights won | Median boss / player mass, 3-6 and 6-12 |
|---|---|---|---|
| Every starting bot (old) | 6 of 14 | 2 of 9 | 4.5x, 4.4x |
| An average share of them | 8 of 14 | 6 of 9 | 2.2x, 2.0x |
| **The smallest ones needed (chosen)** | 9 of 14 | 6 of 9 | 1.25x, 1.25x |

- With 10-20 bots the boss appeared in only 2 of 60 games, at 1.25x the player's mass with every sizing. Both ran out of time.
- New practice fights, 60 per setting: the scripted player wins 85 to 100% at full difficulty, random play 23 to 30% at the easiest.

### Continuing from the Mac's 2M model (1M more steps with 3-6 bots, 3 runs each, 100 identical games)

| Setup | Peak mass, 3-6 bots | Peak mass, 6-12 bots |
|---|---|---|
| Before continuing | 174 | 119 |
| 8 games, learning rate 0.0003 | 151, 163, 114 | 81, 117, 80 |
| 22 games, learning rate 0.0003 | 127, 141, 193 | 84, 78, 82 |
| 22 games, learning rate 0.0001 | 176, 173, 201 | 127, 116, 148 |

- The rate jumps back to its starting value at every stage, and 0.0003 undoes some of what was learned. Running 22 games is not the cause.

The packaged job with levels shrunk to 1/20 (one run per rate, 100 identical games, average peak mass):

| Model | 3-6 bots | 6-12 bots | 10-20 bots |
|---|---|---|---|
| Before the job | 174 | 119 | 87 |
| After 3 levels at 0.0003 | 132 | 83 | 62 |
| After 3 levels at 0.0001 | 168 | 122 | 82 |
| 0.0001, plus one self-play round | 177 | 119 | 89 |

- At 0.0001 it keeps what it learned, but 0.6 to 1M more steps did not clearly improve it either. Hundreds of millions of steps are untested.

### Do the agents chase prey? (cluster run 8391981 at about 4M to 8M steps, 17 to 22 games per model)

One lone cell was placed at 16 angles around the agent in real game states, in place of all the other opponents. +1 means the policy moves straight at it, -1 straight away, 0 ignores it.

| Model | Prey 30% of its mass, at 150 / 300 / 450 units | Threat 150% of its mass, same distances |
|---|---|---|
| Mac, 2M steps | -0.03 / -0.06 / -0.08 | -0.47 / -0.68 / -0.76 |
| Agent 1 | +0.05 / +0.09 / +0.14 | -0.49 / -0.70 / -0.77 |
| Agent 2 | +0.03 / +0.06 / +0.09 | -0.53 / -0.74 / -0.80 |
| Agent 3 | +0.03 / +0.07 / +0.10 | -0.57 / -0.76 / -0.80 |
| Agent 4 | +0.03 / +0.07 / +0.10 | -0.43 / -0.68 / -0.77 |

- They mostly ignore prey. The slight pull away at 2M steps has become a slight pull towards it.
- Both pulls are weaker up close, where they should be strongest.

### Lessons from cluster run 8391981 so far (first 1.2 hours, old size rules)

| Agent | Easy level: cells eaten, first 1.9M / 5.8M to 7.6M steps | Medium level: peak mass, first / latest quarter |
|---|---|---|
| 1 | 0.84 / 2.11 | 92 / 87 (5.2M steps) |
| 2 | 0.70 / 1.06 | 93 / 83 (5.2M steps) |
| 3 | 0.38 / 1.42 | 114 / 93 (2.4M steps) |
| 4 | 0.63 / 1.60 | just started |

- Hunting improved in the easy level. The medium level shows no gain yet.
- The policy is not getting more decisive: entropy stayed near 2.25 throughout (2.89 is fully random).
- Updates are small: 2 to 3% of samples clipped, KL about 0.003.
- 1 to 3% of splits lead to a kill. Wins in boss practice stay near 40%, with 30% of games spent on it.
- Guiding was used in 2 of 40 checks, because the machines run at 2,050 to 3,400 steps/s and the agents drift apart.

### Boss practice wins by difficulty (80 fights each, at fixed difficulty)

| Agent, bots | 0 | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
|---|---|---|---|---|---|---|---|
| Untrained, 3-6 | 32% | 21% | 14% | 0% | 0% | 0% | 0% |
| Untrained, 16-30 | 42% | 26% | 16% | 0% | 0% | 0% | 0% |
| Cluster agent 4, 3-6 | 68% | 59% | 49% | 50% | 44% | 34% | 1% |
| Cluster agent 4, 16-30 | 74% | 61% | 65% | 51% | 40% | 32% | 6% |

### Why do agents move away from prey? (40 normal games per row, nearest prey 200 to 400 units away)

| Model, bots | Only prey on screen: towards / away | Threat also on screen: towards / away |
|---|---|---|
| Agent 1, 3-6 | 63% / 24% | 37% / 46% |
| Agent 4, 3-6 | 64% / 24% | 38% / 44% |
| Agent 1, 6-12 | 54% / 32% | 39% / 41% |

- Only-prey rows leave out times when the agent was split.
- A threat elsewhere on screen is the main reason.
- Prey is also faster: 316 units/s at mass 50 against 233 at mass 200. It retreats about as fast as the agent closes in, so chasing without splitting rarely pays.
- Agents were split 19 to 28% of the time. In 36 to 42% of that time, a cell that could eat a piece was labelled prey. Fixed by decision 34.

### Models ranked for the opponent trial (96 identical games each, 6-12 bots, new size rules)

| Model | Score (mean log peak mass) | Peak mass | Cells eaten |
|---|---|---|---|
| Cluster agent 2 | 4.63 ± 0.09 | 143 | 0.61 |
| Cluster agent 4 | 4.63 ± 0.12 | 182 | 1.46 |
| Mac 2M | 4.58 ± 0.11 | 156 | 0.98 |
| Cluster agent 3 | 4.51 ± 0.11 | 147 | 0.51 |
| Cluster agent 1 | 4.15 ± 0.09 | 92 | 0.31 |
| Mac 1M | 4.12 ± 0.10 | 98 | 0.33 |
| Mac 0.5M | 3.95 ± 0.09 | 76 | 0.28 |

### Physics ticks per decision (training speed, 3 bots)

| Ticks | Steps/s | Trial 1 peak mass | Trial 1 survival |
|---|---|---|---|
| 5 (current) | 2,368 | 185 ± 12 | 1,827 ± 91 |
| 3 | 3,030 | 234 ± 14 | 2,018 ± 88 |
| 2 | 3,513 | 182 ± 12 | 1,818 ± 91 |
| 1 | 4,306 | 214 ± 13 | 2,074 ± 88 |

### Game speed (Direction 1 model part-way through training, 3 bots, 80 games each)

| Game speed | Peak mass | Game seconds survived | Game seconds simulated per CPU second |
|---|---|---|---|
| 1x | 231 ± 17 | 162 ± 8 | 136 |
| 1.5x | 187 ± 16 | 141 ± 9 | 205 |
| 2x | 242 ± 18 | 157 ± 9 | 272 |

- The model was trained at 1x. Training at a higher speed is untested.

### Dropout (3 bots, from scratch, 3 runs each, at 391k steps)

| Dropped | Survival (steps) | Peak mass | Share of updates clipped |
|---|---|---|---|
| 0% | 1,380 to 1,503 | 70 to 85 | 2% |
| 20% | 1,308 to 1,856 | 53 to 79 | 9 to 12% |
| 80% | 370 to 434 | 16 to 18 | 10 to 11% |

- Short runs, so 0% against 20% is not settled. 80% clearly stops it learning.

### Finished cluster agents, head to head (Dec 18; current simulator, 100 identical games per model and setting)

Score is the mean log peak mass (± about 0.14). 0.2 apart is within noise. "Real" means real-game conditions: late actions and no visible map edge.

| Model | Trained | 6-12 bots | 6-12 real | 16-30 bots | 16-30 real | Average |
|---|---|---|---|---|---|---|
| agents_2 | 121M, 8391981 | 5.36 | 5.04 | 4.52 | 4.33 | 4.81 |
| agents_3 | 102M, 8391981 | 5.54 | 5.09 | 4.13 | 4.20 | 4.74 |
| agents_1 | 120M, 8391981 | 5.24 | 4.96 | 4.19 | 4.09 | 4.62 |
| agents_9 (B) | 96M | 5.24 | 4.69 | 4.36 | 4.02 | 4.58 |
| agents_4 | 98M, 8391981 | 5.21 | 4.95 | 4.24 | 3.77 | 4.54 |
| agents_5 (A) | 86M | 4.78 | 4.86 | 3.99 | 3.77 | 4.35 |
| agents_7 (A) | 60M | 4.93 | 4.50 | 4.04 | 3.80 | 4.32 |
| agents_8 (A) | 59M | 4.93 | 4.43 | 3.76 | 3.83 | 4.24 |
| agents_10 (B) | 62M | 4.25 | 4.25 | 3.94 | 3.79 | 4.06 |
| Mac 2M | 2M | 4.25 | 4.29 | 3.46 | 3.30 | 3.83 |
| agents_6 (A) | 114M | 3.95 | 3.82 | 3.78 | 3.45 | 3.75 |
| Nearest-food rule | | 4.07 | 3.05 | 3.78 | 2.96 | 3.46 |

- Median peak mass with 6-12 bots: agents_3 388, agents_2 270, agents_9 250, Mac 2M 70.
- No model beat a boss in 4,800 games. Bosses appeared in 14 of them.
- agents_6 trained longest of group A but plays worst, below the Mac's 2M model. Its split hit rate was 0% in every level.
- A/B test (cluster's own 400-game eval with 16-30 bots): B +29% typical peak mass in normal games, +17% with real-game conditions. Too close to call with 4 against 2 agents: agents_9 is the best of 8397172, agents_10 one of the worst.

## Open ideas (not decided)

- Fewer physics ticks per decision, to speed up training.
- Update the network when the first n of k agents die, with all agents in one arena.
- Reward for successful split attacks, with the success rate logged.
- Raising the difficulty in stages, and starting games at random sizes.
