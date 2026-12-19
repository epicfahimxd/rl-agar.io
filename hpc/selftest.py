"""Quick check that the simulator, the boss and learning work here. Run from the project folder."""
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here if (here / "src").exists() else here.parent))
import torch
import src.env.agario_sim as sim
from src.agents.ppo import PPOAgent, RolloutBuffer

t0 = time.time()
for bots in (3, 6, 10):
    env = sim.AgarIOEnv(num_bots=bots, num_viruses=0)
    env.reset(seed=0)
    for k in range(bots):  # feed the bots to the player one at a time
        me, bot = env.player.cells[0], env.bots[k]
        for other in env.bots:
            other.cells = [sim.Cell(100, 100, 10)]
        me.mass, me.x, me.y = 5000, 2500, 2500
        bot.cells[0].x, bot.cells[0].y = 2500, 2500
        info = env.step(0)[4]
        expected = 1 if k + 1 >= env.boss_needs else 0
        assert info["boss"] == expected, f"boss state {info['boss']} after {k + 1} of {bots} bots"
    me, boss = env.player.cells[0], env.boss.cells[0]
    me.mass, me.x, me.y = boss.mass * 1.3, boss.x, boss.y
    _, reward, done, _, info = env.step(0)
    assert done and info["boss"] == 2 and reward > sim.BOSS_REWARD, "beating the boss did not win the game"

agent = PPOAgent(sim.OBS_DIM, sim.N_ACTIONS, device="cpu")
env = sim.AgarIOEnv(num_bots=3, boss_practice=0.5)
buffer = RolloutBuffer(256, 1, sim.OBS_DIM, torch.device("cpu"))
obs, _ = env.reset(seed=0)
before = agent.network.actor.weight.clone()
for _ in range(256):
    a, lp, v = agent.act(obs[None])
    nxt, r, term, trunc, _ = env.step(int(a[0]))
    buffer.add(torch.tensor(obs[None]), torch.tensor(a), torch.tensor(lp), torch.tensor([r]),
               torch.tensor(v), torch.tensor([float(term or trunc)]))
    obs = env.reset()[0] if term or trunc else nxt
stats = agent.update(buffer, torch.tensor(obs[None]), torch.tensor([float(term or trunc)]))
assert all(map(lambda x: x == x, stats.values())) and not torch.equal(before, agent.network.actor.weight)
print(f"[selftest] OK: boss and learning work ({time.time() - t0:.0f}s)")
