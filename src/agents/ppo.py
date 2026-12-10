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

import os
import json
import math
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .networks import ActorCritic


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
                next_non_terminal = 1.0 - self.dones[t + 1]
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
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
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

        self.network = ActorCritic(obs_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        self.initial_lr = lr

        self.total_updates = 0

    def act(self, obs: np.ndarray) -> tuple:
        """Sample an action given an observation. Returns (action, log_prob, value)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            action, log_prob, _, value = self.network.get_action_and_value(obs_t)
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
        batch_size: int = 256,
        anneal_lr: bool = True,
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

        advantages, returns = buffer.compute_returns_and_advantages(
            last_values, last_dones.to(self.device), self.gamma, self.gae_lambda
        )

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        pg_losses, v_losses, entropy_losses, approx_kls, clip_fracs = [], [], [], [], []

        for _ in range(self.n_epochs):
            for obs_b, act_b, old_lp_b, adv_b, ret_b, old_val_b in buffer.get_flat_batches(
                advantages, returns, batch_size
            ):
                _, new_lp, entropy, new_val = self.network.get_action_and_value(obs_b, act_b)
                new_val = new_val.squeeze(-1)

                # Ratio for IS correction
                log_ratio = new_lp - old_lp_b
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    approx_kls.append(approx_kl.item())
                    clip_fracs.append(((ratio - 1.0).abs() > self.clip_coef).float().mean().item())

                # Policy loss (clipped)
                pg_loss1 = -adv_b * ratio
                pg_loss2 = -adv_b * ratio.clamp(1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (clipped)
                v_loss_unclipped = (new_val - ret_b).pow(2)
                v_clipped = old_val_b + (new_val - old_val_b).clamp(-self.clip_coef, self.clip_coef)
                v_loss_clipped = (v_clipped - ret_b).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()

                loss = pg_loss + self.value_coef * v_loss - self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropy_losses.append(entropy_loss.item())

        self.total_updates += 1

        return {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropy_losses)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_updates": self.total_updates,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt["network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_updates = ckpt.get("total_updates", 0)
