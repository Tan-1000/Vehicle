"""Network modules for the clean server-conditioned proposal policy."""

from __future__ import annotations

import torch
import torch.nn as nn


_EPS = 1e-6


def init_layer(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, n_hidden=2, activation=nn.Tanh):
        super().__init__()
        layers = []
        last = int(in_dim)
        for _ in range(int(n_hidden)):
            layers.append(init_layer(nn.Linear(last, hidden_dim), gain=nn.init.calculate_gain("tanh")))
            layers.append(activation())
            last = hidden_dim
        self.net = nn.Sequential(*layers)
        self.out_dim = last

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, global_obs_dim, hidden_dim=256, n_hidden=2):
        super().__init__()
        self.backbone = MLP(global_obs_dim, hidden_dim, n_hidden)
        self.value = init_layer(nn.Linear(self.backbone.out_dim, 1), gain=1.0)

    def forward(self, global_obs):
        return self.value(self.backbone(global_obs)).squeeze(-1)


def _masked_logits(logits, mask):
    if mask is None:
        return logits
    mask = mask.to(device=logits.device, dtype=torch.bool)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0).expand_as(logits)
    mask = mask.clone()
    empty = ~mask.any(dim=-1)
    if empty.any():
        mask[empty] = True
    return logits.masked_fill(~mask, -1e9)


def _atanh(x):
    x = torch.clamp(x, -0.999999, 0.999999)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


class ServerConditionedHybridActor(nn.Module):
    """Hybrid policy pi(k, u | o) = pi_d(k | o) * pi_c(u | o, k)."""

    def __init__(
        self,
        obs_dim,
        continuous_action_dim,
        n_edge_cpus,
        hidden_dim=256,
        n_hidden=2,
        log_std_init=-0.5,
    ):
        super().__init__()
        self.continuous_action_dim = int(continuous_action_dim)
        self.n_edge_cpus = int(n_edge_cpus)
        self.backbone = MLP(obs_dim, hidden_dim, n_hidden)
        self.cpu_logits = init_layer(nn.Linear(self.backbone.out_dim, n_edge_cpus), gain=0.01)
        self.cont_mean_all = init_layer(
            nn.Linear(self.backbone.out_dim, n_edge_cpus * continuous_action_dim),
            gain=0.01,
        )
        self.log_std = nn.Parameter(torch.full((n_edge_cpus, continuous_action_dim), float(log_std_init)))

    def _raw_mean_all_and_cpu_logits(self, obs, cpu_action_mask=None):
        feat = self.backbone(obs)
        logits = _masked_logits(self.cpu_logits(feat), cpu_action_mask)
        batch = int(obs.shape[0])
        raw_mean_all = self.cont_mean_all(feat).view(batch, self.n_edge_cpus, self.continuous_action_dim)
        raw_mean_all = torch.clamp(raw_mean_all, min=-5.0, max=5.0)
        return raw_mean_all, logits

    def _select_continuous_params(self, raw_mean_all, cpu_action):
        cpu_action = cpu_action.long()
        batch_idx = torch.arange(raw_mean_all.shape[0], device=raw_mean_all.device)
        raw_mean = raw_mean_all[batch_idx, cpu_action]
        log_std_all = self.log_std.clamp(-6.0, 1.0).unsqueeze(0).expand(raw_mean_all.shape[0], -1, -1)
        log_std = log_std_all[batch_idx, cpu_action]
        return raw_mean, torch.exp(log_std)

    def all_continuous_means_and_cpu_logits(self, obs, cpu_action_mask=None):
        raw_mean_all, logits = self._raw_mean_all_and_cpu_logits(obs, cpu_action_mask)
        return torch.tanh(raw_mean_all), logits

    def get_action_and_log_prob(self, obs, deterministic=False, cpu_action_mask=None):
        raw_mean_all, logits = self._raw_mean_all_and_cpu_logits(obs, cpu_action_mask)
        cpu_dist = torch.distributions.Categorical(logits=logits)
        cpu_action = torch.argmax(logits, dim=-1) if deterministic else cpu_dist.sample()
        cpu_log_prob = cpu_dist.log_prob(cpu_action)
        cpu_entropy = cpu_dist.entropy()

        raw_mean, std = self._select_continuous_params(raw_mean_all, cpu_action)
        if deterministic:
            raw = raw_mean
            cont_action = torch.tanh(raw)
            cont_log_prob = torch.zeros(obs.shape[0], device=obs.device)
            cont_entropy = torch.zeros(obs.shape[0], device=obs.device)
        else:
            dist = torch.distributions.Normal(raw_mean, std)
            raw = dist.rsample()
            cont_action = torch.tanh(raw)
            cont_log_prob = dist.log_prob(raw).sum(dim=-1)
            cont_log_prob -= torch.log(1.0 - cont_action.pow(2) + _EPS).sum(dim=-1)
            cont_entropy = dist.entropy().sum(dim=-1)

        return cont_action, cpu_action, cont_log_prob + cpu_log_prob, cont_entropy + cpu_entropy

    def evaluate(self, obs, cont_action, cpu_action, cpu_action_mask=None):
        raw_mean_all, logits = self._raw_mean_all_and_cpu_logits(obs, cpu_action_mask)
        cpu_action = cpu_action.long()
        raw_mean, std = self._select_continuous_params(raw_mean_all, cpu_action)

        raw = _atanh(cont_action)
        dist = torch.distributions.Normal(raw_mean, std)
        cont_log_prob = dist.log_prob(raw).sum(dim=-1)
        cont_log_prob -= torch.log(1.0 - cont_action.pow(2) + _EPS).sum(dim=-1)
        cont_entropy = dist.entropy().sum(dim=-1)

        cpu_dist = torch.distributions.Categorical(logits=logits)
        cpu_log_prob = cpu_dist.log_prob(cpu_action)
        cpu_entropy = cpu_dist.entropy()
        return cont_log_prob + cpu_log_prob, cont_entropy + cpu_entropy, cpu_entropy, cont_entropy
