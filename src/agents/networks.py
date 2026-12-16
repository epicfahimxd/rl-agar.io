"""
Neural network architectures for the Agar.io RL agent.

ActorCritic: shared trunk → actor head (policy) + critic head (value)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0):
    """Orthogonal init as recommended by PPO paper."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """
    Shared-trunk actor-critic for discrete action spaces.
    Uses orthogonal initialization for stability.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()

        # Shared feature extractor
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.Tanh(),
        )

        # Policy head: smaller std init → near-uniform initial policy
        self.actor = layer_init(nn.Linear(hidden_dim // 2, action_dim), std=0.01)

        # Value head: std=1 for value
        self.critic = layer_init(nn.Linear(hidden_dim // 2, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(x))

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        features = self.trunk(x)
        logits = self.actor(features)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(features)
        return action, log_prob, entropy, value


class ActorCriticLSTM(nn.Module):
    """
    LSTM-based actor-critic for recurrent policy (useful for partial observability).
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=False)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        self.actor = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.critic = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    def get_states(
        self,
        x: torch.Tensor,
        lstm_state: tuple,
        done: torch.Tensor,
    ):
        enc = self.encoder(x)
        # Reset hidden state at episode boundaries
        new_hidden = (
            (1.0 - done).view(1, -1, 1) * lstm_state[0],
            (1.0 - done).view(1, -1, 1) * lstm_state[1],
        )
        out, new_lstm = self.lstm(enc.unsqueeze(0), new_hidden)
        return out.squeeze(0), new_lstm

    def get_value(self, x, lstm_state, done):
        hidden, _ = self.get_states(x, lstm_state, done)
        return self.critic(hidden)

    def get_action_and_value(self, x, lstm_state, done, action=None):
        hidden, new_lstm = self.get_states(x, lstm_state, done)
        logits = self.actor(hidden)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(hidden), new_lstm
