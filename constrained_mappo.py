"""Constrained MAPPO for server-conditioned hybrid actions.

This module keeps the actor/environment path clean while adding a reward critic,
a timeout cost critic, and one Lagrange multiplier for deadline violation.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .mappo import MLP, init_layer


class CostCritic(nn.Module):
    def __init__(self, global_obs_dim, num_costs=1, hidden_dim=256, n_hidden=2):
        super().__init__()
        self.num_costs = int(num_costs)
        self.backbone = MLP(global_obs_dim, hidden_dim, n_hidden)
        self.value = init_layer(nn.Linear(self.backbone.out_dim, self.num_costs), gain=1.0)

    def forward(self, global_obs):
        return self.value(self.backbone(global_obs))


class ConstrainedRolloutBuffer:
    def __init__(self, num_agents, obs_dim, action_dim, global_obs_dim,
                 episode_length, n_edge_cpus, num_costs=1, device="cpu"):
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.global_obs_dim = int(global_obs_dim)
        self.episode_length = int(episode_length)
        self.n_edge_cpus = int(n_edge_cpus)
        self.num_costs = int(num_costs)
        self.device = device
        self.reset_storage()

    def reset_storage(self):
        T, N, C = self.episode_length, self.num_agents, self.num_costs
        self.obs = np.zeros((T + 1, N, self.obs_dim), dtype=np.float32)
        self.global_obs = np.zeros((T + 1, self.global_obs_dim), dtype=np.float32)
        self.constraint_vecs = np.zeros((T, N, C), dtype=np.float32)
        self.global_constraint_vecs = np.zeros((T + 1, C), dtype=np.float32)
        self.actions = np.zeros((T, N, self.action_dim), dtype=np.float32)
        self.cpu_actions = np.zeros((T, N), dtype=np.int64)
        self.cpu_action_masks = np.ones((T, N, self.n_edge_cpus), dtype=np.float32)
        self.rewards = np.zeros((T, N), dtype=np.float32)
        self.costs = np.zeros((T, N, C), dtype=np.float32)
        self.dones = np.zeros((T, N), dtype=bool)
        self.reward_values = np.zeros((T + 1, N), dtype=np.float32)
        self.cost_values = np.zeros((T + 1, N, C), dtype=np.float32)
        self.log_probs = np.zeros((T, N), dtype=np.float32)
        self.step = 0

    def insert(self, obs, global_obs, actions, cpu_actions, cpu_action_masks,
               rewards, costs, dones, reward_values, cost_values, log_probs,
               constraint_vecs=None):
        t = self.step
        self.obs[t] = obs
        self.global_obs[t] = global_obs
        if constraint_vecs is not None:
            z = np.asarray(constraint_vecs, dtype=np.float32).reshape(self.num_agents, self.num_costs)
            self.constraint_vecs[t] = z
            self.global_constraint_vecs[t] = z[0]
        self.actions[t] = actions
        self.cpu_actions[t] = cpu_actions
        self.cpu_action_masks[t] = cpu_action_masks
        self.rewards[t] = rewards
        self.costs[t] = costs
        self.dones[t] = dones
        self.reward_values[t] = reward_values
        self.cost_values[t] = cost_values
        self.log_probs[t] = log_probs
        self.step += 1

    def insert_last(self, obs, global_obs, reward_values, cost_values, constraint_vec=None):
        self.obs[self.episode_length] = obs
        self.global_obs[self.episode_length] = global_obs
        if constraint_vec is not None:
            self.global_constraint_vecs[self.episode_length] = np.asarray(constraint_vec, dtype=np.float32).reshape(self.num_costs)
        self.reward_values[self.episode_length] = reward_values
        self.cost_values[self.episode_length] = cost_values

    def compute_gae(self, gamma=0.99, gae_lambda=0.95):
        T, N, C = self.episode_length, self.num_agents, self.num_costs
        self.reward_advantages = np.zeros((T, N), dtype=np.float32)
        self.cost_advantages = np.zeros((T, N, C), dtype=np.float32)

        last_reward_gae = np.zeros(N, dtype=np.float32)
        last_cost_gae = np.zeros((N, C), dtype=np.float32)
        for t in reversed(range(T)):
            not_done = 1.0 - self.dones[t].astype(np.float32)
            reward_delta = (
                self.rewards[t]
                + gamma * self.reward_values[t + 1] * not_done
                - self.reward_values[t]
            )
            last_reward_gae = reward_delta + gamma * gae_lambda * not_done * last_reward_gae
            self.reward_advantages[t] = last_reward_gae

            not_done_c = not_done[:, None]
            cost_delta = (
                self.costs[t]
                + gamma * self.cost_values[t + 1] * not_done_c
                - self.cost_values[t]
            )
            last_cost_gae = cost_delta + gamma * gae_lambda * not_done_c * last_cost_gae
            self.cost_advantages[t] = last_cost_gae

        self.reward_returns = self.reward_advantages + self.reward_values[:T]
        self.cost_returns = self.cost_advantages + self.cost_values[:T]

    def _tensor(self, arr, dtype=None):
        x = torch.as_tensor(arr, device=self.device)
        if dtype is not None:
            x = x.to(dtype=dtype)
        return x

    def sample(self) -> Dict[str, torch.Tensor]:
        T, N, C = self.episode_length, self.num_agents, self.num_costs
        global_rep = np.repeat(self.global_obs[:T, None, :], N, axis=1)
        return {
            "obs": self._tensor(self.obs[:T].reshape(T * N, self.obs_dim), torch.float32),
            "global_obs": self._tensor(global_rep.reshape(T * N, self.global_obs_dim), torch.float32),
            "constraint_vecs": self._tensor(self.constraint_vecs.reshape(T * N, C), torch.float32),
            "global_constraint_vecs": self._tensor(
                np.repeat(self.global_constraint_vecs[:T, None, :], N, axis=1).reshape(T * N, C),
                torch.float32,
            ),
            "actions": self._tensor(self.actions.reshape(T * N, self.action_dim), torch.float32),
            "cpu_actions": self._tensor(self.cpu_actions.reshape(T * N), torch.long),
            "cpu_action_masks": self._tensor(self.cpu_action_masks.reshape(T * N, self.n_edge_cpus), torch.float32),
            "old_log_probs": self._tensor(self.log_probs.reshape(T * N), torch.float32),
            "reward_advantages": self._tensor(self.reward_advantages.reshape(T * N), torch.float32),
            "cost_advantages": self._tensor(self.cost_advantages.reshape(T * N, C), torch.float32),
            "reward_returns": self._tensor(self.reward_returns.reshape(T * N), torch.float32),
            "cost_returns": self._tensor(self.cost_returns.reshape(T * N, C), torch.float32),
        }


class ConstrainedMAPPO:
    def __init__(
        self,
        actor,
        reward_critic,
        cost_critic,
        actor_lr=1e-4,
        reward_critic_lr=1e-4,
        cost_critic_lr=1e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.15,
        entropy_coef=0.01,
        value_loss_coef=0.5,
        max_grad_norm=0.5,
        num_costs=1,
        use_constraint_input=False,
        lambda_timeout_init=1.0,
        lambda_lr=0.03,
        lambda_lr_timeout=None,
        lambda_max=50.0,
        target_timeout_rate=0.05,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.reward_critic = reward_critic.to(self.device)
        self.cost_critic = cost_critic.to(self.device)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.num_costs = int(num_costs)
        self.use_constraint_input = bool(use_constraint_input)
        self.lambda_vec = np.zeros(self.num_costs, dtype=np.float32)
        if self.num_costs > 0:
            self.lambda_vec[0] = float(lambda_timeout_init)
        self.lambda_timeout = float(self.lambda_vec[0]) if self.num_costs > 0 else 0.0
        self.lambda_lr_timeout = float(lambda_lr if lambda_lr_timeout is None else lambda_lr_timeout)
        self.lambda_lr = self.lambda_lr_timeout
        self.lambda_max = float(lambda_max)
        self.target_timeout_rate = float(target_timeout_rate)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.reward_critic_optim = optim.Adam(self.reward_critic.parameters(), lr=float(reward_critic_lr))
        self.cost_critic_optim = optim.Adam(self.cost_critic.parameters(), lr=float(cost_critic_lr))

    @staticmethod
    def _normalize(x):
        return (x - x.mean()) / (x.std(unbiased=False) + 1e-8)

    def _actor_obs(self, obs, constraint_vecs=None):
        if not self.use_constraint_input:
            return obs
        if constraint_vecs is None:
            raise ValueError("constraint_vecs are required when use_constraint_input=True")
        return torch.cat([obs, constraint_vecs.to(device=obs.device, dtype=obs.dtype)], dim=-1)

    def _critic_obs(self, global_obs, constraint_vec=None):
        if not self.use_constraint_input:
            return global_obs
        if constraint_vec is None:
            raise ValueError("constraint_vec is required when use_constraint_input=True")
        return torch.cat([global_obs, constraint_vec.to(device=global_obs.device, dtype=global_obs.dtype)], dim=-1)

    @torch.no_grad()
    def get_actions(self, obs_np, constraint_vecs_np=None, deterministic=False, cpu_action_mask=None):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        z = None if constraint_vecs_np is None else torch.as_tensor(constraint_vecs_np, dtype=torch.float32, device=self.device)
        actor_obs = self._actor_obs(obs, z)
        mask = None if cpu_action_mask is None else torch.as_tensor(cpu_action_mask, dtype=torch.float32, device=self.device)
        cont, cpu, logp, _ = self.actor.get_action_and_log_prob(actor_obs, deterministic, mask)
        return cont.cpu().numpy(), cpu.cpu().numpy(), logp.cpu().numpy()

    @torch.no_grad()
    def get_values(self, global_obs_np, num_agents, constraint_vec_np=None):
        go = torch.as_tensor(global_obs_np[None, :], dtype=torch.float32, device=self.device)
        if constraint_vec_np is not None:
            z = torch.as_tensor(constraint_vec_np[None, :], dtype=torch.float32, device=self.device)
        else:
            z = None
        critic_go = self._critic_obs(go, z)
        reward_v = self.reward_critic(critic_go).cpu().numpy().reshape(-1)[0]
        cost_v = self.cost_critic(critic_go).cpu().numpy().reshape(1, -1)[0]
        reward_values = np.full(int(num_agents), float(reward_v), dtype=np.float32)
        cost_values = np.repeat(cost_v[None, :], int(num_agents), axis=0).astype(np.float32)
        return reward_values, cost_values

    @torch.no_grad()
    def get_all_continuous_means_and_cpu_logits(self, obs_np, constraint_vecs_np=None, cpu_action_mask=None):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        z = None if constraint_vecs_np is None else torch.as_tensor(constraint_vecs_np, dtype=torch.float32, device=self.device)
        actor_obs = self._actor_obs(obs, z)
        mask = None if cpu_action_mask is None else torch.as_tensor(cpu_action_mask, dtype=torch.float32, device=self.device)
        cont_mean_all, logits = self.actor.all_continuous_means_and_cpu_logits(actor_obs, mask)
        return cont_mean_all.cpu().numpy(), logits.cpu().numpy()

    def update_lambda(self, episode_timeout_rate):
        gap = float(episode_timeout_rate) - self.target_timeout_rate
        self.lambda_timeout = float(np.clip(
            self.lambda_timeout + self.lambda_lr_timeout * gap,
            0.0,
            self.lambda_max,
        ))
        if self.num_costs > 0:
            self.lambda_vec[0] = self.lambda_timeout
        return self.lambda_timeout, gap

    def update_lambdas(self, episode_timeout_rate):
        timeout_gap = float(episode_timeout_rate) - self.target_timeout_rate
        self.lambda_vec[0] = float(np.clip(
            self.lambda_vec[0] + self.lambda_lr_timeout * timeout_gap,
            0.0,
            self.lambda_max,
        ))
        self.lambda_timeout = float(self.lambda_vec[0])
        return self.lambda_vec.copy(), timeout_gap

    def get_constraint_vec(self):
        return (self.lambda_vec / max(self.lambda_max, 1e-12)).astype(np.float32)

    def train(self, buffer, mini_batch_size=256, ppo_epochs=4, lambda_vec=None):
        data = buffer.sample()
        adv_reward = self._normalize(data["reward_advantages"])
        adv_cost = data["cost_advantages"]
        adv_cost = (adv_cost - adv_cost.mean(dim=0, keepdim=True)) / (adv_cost.std(dim=0, unbiased=False, keepdim=True) + 1e-8)
        lam_np = self.lambda_vec if lambda_vec is None else np.asarray(lambda_vec, dtype=np.float32)
        lambda_tensor = torch.as_tensor(lam_np, dtype=torch.float32, device=self.device)
        adv_total = self._normalize(adv_reward - torch.sum(lambda_tensor * adv_cost, dim=-1))

        n = adv_total.shape[0]
        indices = torch.randperm(n, device=self.device)
        log_std_flat = self.actor.log_std.detach().reshape(-1).cpu().numpy()
        stats = {
            "actor_loss": 0.0,
            "reward_critic_loss": 0.0,
            "cost_critic_loss": 0.0,
            "entropy": 0.0,
            "cpu_entropy": 0.0,
            "continuous_entropy": 0.0,
            "lambda_timeout": float(self.lambda_vec[0]) if self.num_costs > 0 else 0.0,
            "target_timeout_rate": float(self.target_timeout_rate),
            "cont_log_std_0": float(log_std_flat[0]) if log_std_flat.size > 0 else 0.0,
            "cont_log_std_1": float(log_std_flat[1]) if log_std_flat.size > 1 else 0.0,
        }
        updates = 0

        for _ in range(int(ppo_epochs)):
            indices = indices[torch.randperm(n, device=self.device)]
            for start in range(0, n, int(mini_batch_size)):
                idx = indices[start:start + int(mini_batch_size)]
                actor_obs = self._actor_obs(data["obs"][idx], data["constraint_vecs"][idx])
                logp, entropy, cpu_entropy, cont_entropy = self.actor.evaluate(
                    actor_obs,
                    data["actions"][idx],
                    data["cpu_actions"][idx],
                    data["cpu_action_masks"][idx],
                )
                ratio = torch.exp(logp - data["old_log_probs"][idx])
                surr1 = ratio * adv_total[idx]
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * adv_total[idx]
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()

                critic_obs = self._critic_obs(data["global_obs"][idx], data["global_constraint_vecs"][idx])
                reward_values = self.reward_critic(critic_obs)
                reward_critic_loss = self.value_loss_coef * ((reward_values - data["reward_returns"][idx]) ** 2).mean()

                cost_values = self.cost_critic(critic_obs)
                cost_critic_loss = self.value_loss_coef * ((cost_values - data["cost_returns"][idx]) ** 2).mean()

                self.actor_optim.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optim.step()

                self.reward_critic_optim.zero_grad(set_to_none=True)
                reward_critic_loss.backward()
                nn.utils.clip_grad_norm_(self.reward_critic.parameters(), self.max_grad_norm)
                self.reward_critic_optim.step()

                self.cost_critic_optim.zero_grad(set_to_none=True)
                cost_critic_loss.backward()
                nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
                self.cost_critic_optim.step()

                stats["actor_loss"] += float(actor_loss.item())
                stats["reward_critic_loss"] += float(reward_critic_loss.item())
                stats["cost_critic_loss"] += float(cost_critic_loss.item())
                stats["entropy"] += float(entropy.mean().item())
                stats["cpu_entropy"] += float(cpu_entropy.mean().item())
                stats["continuous_entropy"] += float(cont_entropy.mean().item())
                updates += 1

        for key in ("actor_loss", "reward_critic_loss", "cost_critic_loss", "entropy", "cpu_entropy", "continuous_entropy"):
            stats[key] /= max(updates, 1)
        log_std_flat = self.actor.log_std.detach().reshape(-1).cpu().numpy()
        stats["cont_log_std_0"] = float(log_std_flat[0]) if log_std_flat.size > 0 else 0.0
        stats["cont_log_std_1"] = float(log_std_flat[1]) if log_std_flat.size > 1 else 0.0
        return stats
