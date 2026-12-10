# Agar.io Reinforcement Learning Bot

A complete PPO-based RL agent for [Agar.io](https://agar.io) — trains in a fast Python simulation, then deploys directly to the real website via Playwright browser automation.

## Architecture

```
Simulation (fast) ──► Train PPO agent ──► Deploy to real agar.io
  agario_sim.py           train.py            play_real.py
                        (checkpoints/)      (Playwright + CV)
```

### Algorithm: Proximal Policy Optimization (PPO)
- Shared actor-critic network (MLP, 256 hidden units)
- Generalized Advantage Estimation (GAE, λ=0.95)
- Clipped surrogate objective (ε=0.2)
- Entropy bonus for exploration
- Learning rate annealing

### State Space (101-dim feature vector)
| Component | Dim | Description |
|-----------|-----|-------------|
| Own mass | 1 | log-normalised cell mass |
| Border distances | 4 | distance to map edges |
| Nearest 20 food pellets | 60 | (dx, dy, mass_ratio) each |
| Nearest 10 threats | 30 | enemies bigger than you |
| Nearest 10 targets | 30 | enemies smaller than you |

### Action Space (18 discrete actions)
- **0–15**: Move in 16 directions (every 22.5°)
- **16**: Split (Space key)
- **17**: Eject mass (W key)

### Reward Function
```
reward = log(mass_t) - log(mass_{t-1})   # log mass growth
       - 2.0  if eaten (death)
       + 0.001 per step  (survival bonus)
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -m playwright install chromium
```

### 2. Train the agent (simulation)
```bash
python train.py
```

Options:
```
--total-steps 2_000_000   # training budget
--n-envs 4                # parallel environments
--n-steps 512             # steps per rollout
--resume checkpoints/latest.pt  # continue training
```

### 3. Watch the training dashboard
```bash
python dashboard.py
# → open http://127.0.0.1:7860
```

### 4. Play on real agar.io
```bash
# Install Playwright browsers (once)
python -m playwright install chromium

# Run the bot (opens a browser you can watch)
python play_real.py --model checkpoints/latest.pt
```

Options:
```
--headless       # no visible browser (faster)
--greedy         # deterministic policy (argmax)
--episodes 5     # stop after 5 episodes
--nickname MyBot # in-game name
```

## Project Structure

```
agario-rl/
├── src/
│   ├── env/
│   │   ├── agario_sim.py      # Gymnasium simulation environment
│   │   └── agario_real.py     # Real agar.io Playwright environment
│   ├── agents/
│   │   ├── ppo.py             # PPO training algorithm
│   │   └── networks.py        # Actor-Critic neural networks
│   └── utils/
│       └── logger.py          # Metrics logger for dashboard
├── train.py                   # Training entry point
├── play_real.py               # Real game deployment
├── dashboard.py               # FastAPI monitoring dashboard
├── checkpoints/               # Saved model weights
├── models/                    # Final models
└── logs/                      # Training metrics (JSONL)
```

## Real Game Notes

The bot controls agar.io in two ways:

1. **JS injection** (primary): Hooks into agar.io's internal cell map to get precise positions and masses of all visible entities.
2. **OpenCV fallback**: Takes screenshots and uses Hough circle detection to identify cells when JS injection doesn't work.

Mouse movements control direction; Space = split, W = eject mass.

## Tips for Better Performance

- **Train longer**: 5–10M steps gives significantly better results
- **More environments**: `--n-envs 8` speeds up training (uses more CPU)
- **Larger network**: `--hidden-dim 512` for more complex strategies
- **Curriculum**: Start with fewer/easier bots (`--num-bots 3`) then increase

## Roadmap

- [ ] Curriculum learning (progressive difficulty)
- [ ] LSTM policy for partial observability memory
- [ ] Multi-agent self-play training
- [ ] CNN policy for direct pixel input
- [ ] WebSocket packet capture for more reliable real-game state
