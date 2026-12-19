"""
Proximal Policy Optimization (PPO) agent for Agar.io.

Implements the clipped surrogate objective from:
  Schulman et al. (2017) "Proximal Policy Optimization Algorithms"
  https://arxiv.org/abs/1707.06347

Key features:
- Generalized Advantage Estimation (GAE)
- Value function clipping
- Entropy bonus for exploration
- Gradient clipping
- Orthogonal weight initialization
- Learning rate annealing
"""

from __future__ import annotations

import copy
import os
import json
import math
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .networks import ActorCritic

#== GUIDE: learning partly from a better run's choices (src/utils/pool.py)
GUIDE_SHARE = 0.25     #== GUIDE: share of the samples, picked at random, that also learn from the guide
GUIDE_STRENGTH = 0.1   #== GUIDE: weight of "do what the guide would do" right after picking one


#== TUNABLES are marked "#==" (search for it). Where each one is really set:
#==   "CLI"  = train.py passes it, so the default here is IGNORED when you run train.py
#==            (change it with the flag, e.g. python train.py --lr 1e-4)
#==   "HERE" = train.py does not pass it, so edit the value in this file
#== REWARD is not in this file. It is computed in src/env/agario_sim.py, step()
#== (search "#== REWARD") and only arrives here as buffer.rewards.
class RolloutBuffer:
    """Fixed-size circular buffer for PPO rollout data."""

    def __init__(self, n_steps: int, n_envs: int, obs_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device

        self.obs = torch.zeros(n_steps, n_envs, obs_dim, device=device)
        self.actions = torch.zeros(n_steps, n_envs, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(n_steps, n_envs, device=device)
        self.rewards = torch.zeros(n_steps, n_envs, device=device)
        self.values = torch.zeros(n_steps, n_envs, device=device)
        self.dones = torch.zeros(n_steps, n_envs, device=device)

        self.ptr = 0
        self.full = False

    def add(self, obs, action, log_prob, reward, value, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value.view(self.n_envs)
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.n_steps
        if self.ptr == 0:
            self.full = True

    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        last_dones: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros(self.n_envs, device=self.device)
        last_val = last_values.squeeze(-1)
        last_done = last_dones.float()

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - last_done
                next_values = last_val
            else:
                # dones[t] is stored after step t, so it says whether step t ended the episode
                next_non_terminal = 1.0 - self.dones[t]
                next_values = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns

    def get_flat_batches(self, advantages, returns, batch_size: int):
        """Yield random mini-batches from the rollout."""
        total = self.n_steps * self.n_envs
        obs_flat = self.obs.view(total, -1)
        act_flat = self.actions.view(total)
        lp_flat = self.log_probs.view(total)
        adv_flat = advantages.view(total)
        ret_flat = returns.view(total)
        val_flat = self.values.view(total)

        indices = torch.randperm(total, device=self.device)
        for start in range(0, total, batch_size):
            idx = indices[start: start + batch_size]
            yield (
                obs_flat[idx],
                act_flat[idx],
                lp_flat[idx],
                adv_flat[idx],
                ret_flat[idx],
                val_flat[idx],
            )


class PPOAgent:
    """
    PPO agent that wraps the actor-critic network and training logic.

    Usage:
        agent = PPOAgent(obs_dim=101, action_dim=18)
        # collect rollout, then:
        stats = agent.update(buffer, last_values, last_dones)
        agent.save("models/agent.pt")
        agent.load("models/agent.pt")
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,  #== CLI --hidden-dim: network width; changing it needs a fresh start
        dropout: float = 0.0,  #== CLI --dropout
        lr: float = 3e-4,  #== CLI --lr: step size; falls linearly to ~0 over each run
        gamma: float = 0.99,  #== CLI --gamma: how far ahead it plans; 0.99 is ~100 decisions (~8 s)
        gae_lambda: float = 0.95,  #== CLI --gae-lambda: lower = less noise, more bias
        clip_coef: float = 0.2,  #== CLI --clip-coef: max policy change per update (also clips value)
        value_coef: float = 0.5,  #== HERE: weight of the value loss
        entropy_coef: float = 0.01,  #== CLI --entropy-coef (train.py uses 0.003): higher = explores more
        max_grad_norm: float = 0.5,  #== HERE: gradient clipping
        n_epochs: int = 4,  #== CLI --n-epochs: passes over each rollout
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs

        self.network = ActorCritic(obs_dim, action_dim, hidden_dim, dropout=dropout).to(self.device)
        self.network.eval()  # dropout is only on inside update()
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)  #== HERE: Adam eps
        self.initial_lr = lr

        self.total_updates = 0

        # Share of each choice spread evenly over all actions. train.py lowers it to 0 as
        # training goes on; it only changes between rollouts, so acting and learning agree.
        self.even_mix = 0.0
        self.guide, self.guide_pull = None, 0.0  # set by set_guide()
        self.practice_skill = 0.0      # how hard boss practice is for it, 0 to 1 (see train.py)
        self.trained_inputs = obs_dim  # fewer after loading a model from before inputs were added
        self.loaded_even_mix = 0.0  # what a loaded checkpoint was training with

    def act(self, obs: np.ndarray) -> tuple:
        """Sample an action given an observation. Returns (action, log_prob, value)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            action, log_prob, _, value = self.network.get_action_and_value(
                obs_t, even_mix=self.even_mix)
        return (
            action.cpu().numpy(),
            log_prob.cpu().numpy(),
            value.cpu().numpy(),
        )

    def act_greedy(self, obs: np.ndarray) -> np.ndarray:
        """Greedy action (highest logit) for evaluation / deployment."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            features = self.network.trunk(obs_t)
            logits = self.network.actor(features)
            return logits.argmax(dim=-1).cpu().numpy()

    def update(
        self,
        buffer: RolloutBuffer,
        last_obs: torch.Tensor,
        last_dones: torch.Tensor,
        batch_size: int = 256,  #== CLI --batch-size: samples per gradient step
        anneal_lr: bool = True,  #== HERE / train.py: False keeps lr constant
        progress: float = 0.0,
    ) -> Dict[str, float]:
        """
        Run n_epochs of PPO updates on the collected rollout.

        Args:
            buffer: filled RolloutBuffer
            last_obs: observations after final step (for value bootstrap)
            last_dones: done flags after final step
            batch_size: mini-batch size
            anneal_lr: linearly decay LR to 0
            progress: training progress in [0,1] for LR annealing

        Returns:
            Dict of training statistics
        """
        if anneal_lr:
            lr_now = self.initial_lr * (1.0 - progress)
            lr_now = max(lr_now, 1e-7)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

        with torch.no_grad():
            last_values = self.network.get_value(last_obs.to(self.device))

        #== REWARD ENTERS HERE: buffer.rewards -> returns (ret_b) and advantages (adv_b)
        advantages, returns = buffer.compute_returns_and_advantages(
            last_values, last_dones.to(self.device), self.gamma, self.gae_lambda
        )

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        pg_losses, v_losses, entropy_losses, approx_kls, clip_fracs = [], [], [], [], []

        guided, guide_gaps = self.guide is not None and self.guide_pull > 0, []
        self.network.train()
        for _ in range(self.n_epochs):
            for obs_b, act_b, old_lp_b, adv_b, ret_b, old_val_b in buffer.get_flat_batches(
                advantages, returns, batch_size
            ):
                _, new_lp, entropy, new_val = self.network.get_action_and_value(
                    obs_b, act_b, even_mix=self.even_mix)
                new_val = new_val.squeeze(-1)

                # Ratio for IS correction
                log_ratio = new_lp - old_lp_b
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    approx_kls.append(approx_kl.item())
                    clip_fracs.append(((ratio - 1.0).abs() > self.clip_coef).float().mean().item())

                #== LOSS, not reward: how the network learns from adv_b / ret_b. Tunable: clip_coef
                # Policy loss (clipped)
                pg_loss1 = -adv_b * ratio
                pg_loss2 = -adv_b * ratio.clamp(1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                #== Same clip_coef is reused here, in reward units: big returns move at most 0.2 per update
                # Value loss (clipped)
                v_loss_unclipped = (new_val - ret_b).pow(2)
                v_clipped = old_val_b + (new_val - old_val_b).clamp(-self.clip_coef, self.clip_coef)
                v_loss_clipped = (v_clipped - ret_b).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()

                #== Total loss. Tunable: value_coef, entropy_coef
                loss = pg_loss + self.value_coef * v_loss - self.entropy_coef * entropy_loss

                if guided:
                    # The batch is shuffled, so its first part is a random sample
                    part = obs_b[:max(1, int(GUIDE_SHARE * len(obs_b)))]
                    with torch.no_grad():
                        aim = F.log_softmax(self.guide.actor(self.guide.trunk(part)), dim=-1)
                    ours = F.log_softmax(self.network.actor(self.network.trunk(part)), dim=-1)
                    guide_loss = F.kl_div(ours, aim, log_target=True, reduction="batchmean")
                    loss = loss + GUIDE_STRENGTH * self.guide_pull * guide_loss
                    guide_gaps.append(guide_loss.item())

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropy_losses.append(entropy_loss.item())

        self.network.eval()
        self.total_updates += 1

        return {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropy_losses)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "lr": self.optimizer.param_groups[0]["lr"],
            **({"guide_gap": float(np.mean(guide_gaps)), "guide_pull": self.guide_pull} if guided else {}),
        }

    def set_guide(self, path):
        """Learn partly from another model's choices from now on (None = stop)."""
        self.guide, self.guide_pull = None, 0.0
        if path:
            guide = copy.deepcopy(self.network)
            guide.load_state_dict(torch.load(path, map_location=self.device)["network"])
            self.guide, self.guide_pull = guide.eval().requires_grad_(False), 1.0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_updates": self.total_updates,
            "even_mix": self.even_mix,
            "practice_skill": self.practice_skill,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.practice_skill = ckpt.get("practice_skill", 0.0)
        self.trained_inputs = ckpt["network"]["trunk.0.weight"].shape[1]
        self._pad_new_inputs(ckpt)
        self.network.load_state_dict(ckpt["network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_updates = ckpt.get("total_updates", 0)
        self.loaded_even_mix = ckpt.get("even_mix", 0.0)

    def _pad_new_inputs(self, ckpt: Dict[str, Any]):
        """
        Let checkpoints from before observations were appended still load. The new
        inputs get zero weights, so the policy ignores them until it is trained.
        """
        key = "trunk.0.weight"
        old = ckpt["network"][key]
        missing = self.network.state_dict()[key].shape[1] - old.shape[1]
        if missing <= 0:
            return

        def pad(t):
            return torch.cat([t, t.new_zeros(t.shape[0], missing)], dim=1)

        ckpt["network"][key] = pad(old)
        for state in ckpt["optimizer"]["state"].values():
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state and state[name].shape == old.shape:
                    state[name] = pad(state[name])
