"""Shared configuration and argparse wiring for the clean proposal path."""

from __future__ import annotations

import argparse
from typing import Tuple

from .env import EnvConfig


DEFAULTS = {
    # Run settings.
    "total_episodes": 1000,
    "steps_per_episode": 10,
    "seed": 66,
    "device": "auto",
    "torch_num_threads": 1,
    "print_every": 10,
    "output_dir": "compare_logs",
    "save_checkpoints": False,
    # Environment.
    "num_vehicles": 35,
    "num_uavs": 10,
    "n_serving_uavs": 3,
    "max_vehicles_per_uav": 15,
    "area_length": 1000.0,
    "area_width": 1000.0,
    "uav_altitude_m": 100.0,
    "uav_grid_cols": 5,
    "total_bandwidth_hz": 50e6,
    "backhaul_bw_hz": 100e6,
    "veh_cpu_freq_max_hz": 1e9,
    "tx_power_max_watt": 1.0,
    "vehicle_tx_circuit_power_watt": 0.4,
    "vehicle_local_circuit_power_watt": 0.0,
    "tx_power_amplifier_coef": 2,
    "edge_cpu_freqs_hz": "20e9,35e9,45e9",
    "edge_cpu_positions": "300,300;600,300;450,600",
    "edge_cpu_min_alloc_hz": 1e7,
    "task_size_min_kb": 1024.0,
    "task_size_max_kb": 2048.0,
    "cycles_per_bit": 50.0,
    "deadline_s": 0.5,
    # HD user-centric cell-free UAV uplink.
    "uav_antennas": 4,
    "access_receiver": "mmse",
    "hd_ul_fraction": 1.0,
    "channel_small_fading": True,
    "rician_k_factor": 3.0,
    "ul_overhead_ratio": 0.1,
    "fronthaul_mode": "pdf_ideal",
    # Guarded access.
    "candidate_pool_size": 10,
    "access_guard_eta": 0.95,
    "access_delay_guard": 1.05,
    "w_access": 1.0,
    "w_fronthaul": 0.2,
    "w_load": 0.2,
    # Environment reward diagnostics.
    "reward_energy_weight": 10.0,
    "reward_delay_weight": 5.0,
    "delay_under_weight": 0.2,
    "delay_over_weight": 8.0,
    "energy_ref_j": 1.0,
    "delay_cost_cap": 50.0,
    # Proposal network and PPO.
    "actor_lr": 1e-4,
    "critic_lr": 1e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.15,
    "entropy_coef": 0.02,
    "value_loss_coef": 0.5,
    "max_grad_norm": 0.5,
    "hidden_dim": 256,
    "n_hidden": 2,
    "log_std_init": -0.3,
    "mini_batch_size": 256,
    "ppo_epochs": 4,
    "proposal_log_train_behavior": True,
    # Constrained/Lagrange proposal.
    "constrained_energy_ref_j": 0.5,
    "target_timeout_rate": 0.04,
    "timeout_cost_mode": "mixed",
    "timeout_event_weight": 1.0,
    "timeout_violation_weight": 3.0,
    "timeout_margin_ratio": 0.05,
    "timeout_margin_weight": 0.03,
    "timeout_sigmoid_k": 30.0,
    "edge_bottleneck_weight": 2.0,
    "lambda_timeout_init": 3.0,
    "lambda_timeout_lr": 0.1,
    "lambda_max": 100.0,
    # Baseline reward.
    "baseline_reward_energy_weight": 3.0,
    "baseline_reward_delay_weight": 10.0,
    "baseline_timeout_event_weight": 2.0,
    "baseline_timeout_violation_weight": 1.0,
    "baseline_delay_cost_cap": 50.0,
    "baseline_local_violation_weight": 1.0,
    "baseline_edge_violation_weight": 1.0,
    # H-MADRL baseline.
    "hmadrl_madqn_lr": 1e-4,
    "hmadrl_madqn_gamma": 0.99,
    "hmadrl_madqn_epsilon_start": 1.0,
    "hmadrl_madqn_epsilon_end": 0.05,
    "hmadrl_madqn_epsilon_decay": 500,
    "hmadrl_madqn_replay_size": 100000,
    "hmadrl_madqn_batch_size": 256,
    "hmadrl_mappo_lr": 1e-4,
    "hmadrl_mappo_epochs": 4,
    "hmadrl_entropy_coef": 0.01,
    "hmadrl_edge_path_weight": 0.5,
    "hmadrl_offload_anchor_value": 0.9,
    "hmadrl_offload_anchor_coef": 0.2,
    "hmadrl_offload_max": 1.0,
    "hmadrl_server_proxy_weight": 0.5,
    "hmadrl_server_capacity_weight": 0.25,
    "hmadrl_server_load_balance_weight": 0.5,
    "hmadrl_eval_episodes": 1,
    "hmadrl_eval_interval": 1,
    "hmadrl_log_train_behavior": True,
    # DAP-DDPG baseline.
    "dap_ddpg_server_x": 500.0,
    "dap_ddpg_server_y": 500.0,
    "dap_ddpg_total_cpu_hz": None,
    "dap_ddpg_total_cpu_fraction": 0.7,
    "dap_ddpg_fixed_tx_power_watt": 1.0,
    "dap_ddpg_actor_lr": 3e-5,
    "dap_ddpg_critic_lr": 3e-4,
    "dap_ddpg_gamma": 0.99,
    "dap_ddpg_tau": 0.005,
    "dap_ddpg_batch_size": 256,
    "dap_ddpg_replay_size": 100000,
    "dap_ddpg_warmup_steps": 3000,
    "dap_ddpg_per_alpha": 0.6,
    "dap_ddpg_per_beta_start": 0.4,
    "dap_ddpg_per_beta_frames": 100000,
    "dap_ddpg_diffusion_steps": 8,
    "dap_ddpg_diffusion_noise_scale": 0.10,
    "dap_ddpg_diffusion_lr": 1e-4,
    "dap_ddpg_cpu_alloc_floor_mix": 0.2,
    "dap_ddpg_policy_delay": 2,
    "dap_ddpg_disable_updates": False,
    "dap_ddpg_uniform_cpu_alloc": False,
    "dap_ddpg_eval_episodes": 1,
    "dap_ddpg_eval_interval": 1,
    "dap_ddpg_log_train_behavior": False,
    "dap_ddpg_local_safety_coef": 5.0,
    "dap_ddpg_offload_anchor_coef": 0.05,
    "dap_ddpg_offload_anchor_value": 0.5,
    "dap_ddpg_cpu_prior_mode": "demand",
    "dap_ddpg_cpu_residual_weight": 0.2,
    # Additional baselines.
    "heuristic_total_episodes": 100,
    "mappo_discrete_lr": 1e-4,
    "mappo_discrete_critic_lr": 1e-4,
    "mappo_discrete_gamma": 0.99,
    "mappo_discrete_gae_lambda": 0.95,
    "mappo_discrete_clip_epsilon": 0.15,
    "mappo_discrete_entropy_coef": 0.05,
    "mappo_discrete_entropy_target_frac": 0.35,
    "mappo_discrete_entropy_target_coef": 0.05,
    "mappo_discrete_temperature": 1.25,
    "mappo_discrete_logit_clip": 2.5,
    "mappo_discrete_value_loss_coef": 0.5,
    "mappo_discrete_ppo_epochs": 4,
    "mappo_discrete_mini_batch_size": 256,
    "mappo_eval_episodes": 1,
    "mappo_eval_interval": 1,
    "mappo_eval_mode": "sample",
    "mappo_log_train_behavior": True,
    "mappo_continuous_cpu_residual_weight": 1.0,
    "cellular_lr": 1e-4,
    "cellular_critic_lr": 1e-4,
    "cellular_entropy_coef": 0.01,
    "cellular_ppo_epochs": 4,
    "cellular_mini_batch_size": 256,
    "cellular_access_rule": "nearest",
}


def parse_freqs(text: str) -> Tuple[float, ...]:
    return tuple(float(x.strip()) for x in str(text).split(",") if x.strip())


def parse_positions(text: str) -> Tuple[Tuple[float, float], ...]:
    positions = []
    for block in str(text).split(";"):
        if not block.strip():
            continue
        xy = [float(x.strip()) for x in block.split(",") if x.strip()]
        if len(xy) < 2:
            raise ValueError("edge_cpu_positions must use 'x,y;x,y;...' format")
        positions.append((xy[0], xy[1]))
    return tuple(positions)


def add_shared_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    d = DEFAULTS
    parser.add_argument("--total_episodes", "--episodes", dest="total_episodes", type=int, default=d["total_episodes"])
    parser.add_argument("--steps_per_episode", type=int, default=d["steps_per_episode"])
    parser.add_argument("--seed", type=int, default=d["seed"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=d["device"])
    parser.add_argument("--torch_num_threads", type=int, default=d["torch_num_threads"])
    parser.add_argument("--print_every", type=int, default=d["print_every"])
    parser.add_argument("--output_dir", type=str, default=d["output_dir"])
    parser.add_argument("--save_checkpoints", action="store_true", default=d["save_checkpoints"])

    parser.add_argument("--num_vehicles", type=int, default=d["num_vehicles"])
    parser.add_argument("--num_uavs", type=int, default=d["num_uavs"])
    parser.add_argument("--n_serving_uavs", type=int, default=d["n_serving_uavs"])
    parser.add_argument("--max_vehicles_per_uav", type=int, default=d["max_vehicles_per_uav"])
    parser.add_argument("--area_length", type=float, default=d["area_length"])
    parser.add_argument("--area_width", type=float, default=d["area_width"])
    parser.add_argument("--uav_altitude_m", type=float, default=d["uav_altitude_m"])
    parser.add_argument("--uav_grid_cols", type=int, default=d["uav_grid_cols"])
    parser.add_argument("--total_bandwidth_hz", type=float, default=d["total_bandwidth_hz"])
    parser.add_argument("--backhaul_bw_hz", type=float, default=d["backhaul_bw_hz"])
    parser.add_argument("--veh_cpu_freq_max_hz", type=float, default=d["veh_cpu_freq_max_hz"])
    parser.add_argument("--tx_power_max_watt", type=float, default=d["tx_power_max_watt"])
    parser.add_argument(
        "--vehicle_tx_circuit_power_watt",
        type=float,
        default=d["vehicle_tx_circuit_power_watt"],
        help="Fixed RF/baseband circuit power P_t during active UL transmission.",
    )
    parser.add_argument(
        "--vehicle_local_circuit_power_watt",
        type=float,
        default=d["vehicle_local_circuit_power_watt"],
        help="Optional fixed local-compute circuit power; default 0 keeps the current MD-side model.",
    )
    parser.add_argument(
        "--tx_power_amplifier_coef",
        type=float,
        default=d["tx_power_amplifier_coef"],
        help=(
            "Linear amplifier coefficient for UL transmit power, corresponding "
            "to alpha_t in the PDF model. alpha=1/PA_efficiency."
        ),
    )
    parser.add_argument("--edge_cpu_freqs_hz", type=str, default=d["edge_cpu_freqs_hz"])
    parser.add_argument("--edge_cpu_positions", type=str, default=d["edge_cpu_positions"])
    parser.add_argument("--edge_cpu_min_alloc_hz", type=float, default=d["edge_cpu_min_alloc_hz"])
    parser.add_argument("--task_size_min_kb", type=float, default=d["task_size_min_kb"])
    parser.add_argument("--task_size_max_kb", type=float, default=d["task_size_max_kb"])
    parser.add_argument("--cycles_per_bit", type=float, default=d["cycles_per_bit"])
    parser.add_argument("--deadline_s", type=float, default=d["deadline_s"])

    parser.add_argument("--uav_antennas", type=int, default=d["uav_antennas"])
    parser.add_argument("--access_receiver", choices=["mrc", "mmse"], default=d["access_receiver"])
    parser.add_argument("--hd_ul_fraction", type=float, default=d["hd_ul_fraction"])
    parser.add_argument("--channel_small_fading", action=argparse.BooleanOptionalAction, default=d["channel_small_fading"])
    parser.add_argument("--rician_k_factor", type=float, default=d["rician_k_factor"])
    parser.add_argument(
        "--ul_overhead_ratio",
        type=float,
        default=d["ul_overhead_ratio"],
        help="UL protocol/control overhead ratio v_u. Effective UL delay is multiplied by (1 + v_u).",
    )
    parser.add_argument(
        "--fronthaul_mode",
        type=str,
        default=d["fronthaul_mode"],
        choices=["pdf_ideal", "wireless_extended"],
        help=(
            "pdf_ideal ignores explicit AP/UAV-to-edge fronthaul delay to match "
            "the PDF edge-server abstraction; wireless_extended keeps the old "
            "simplified fronthaul delay."
        ),
    )

    parser.add_argument("--candidate_pool_size", type=int, default=d["candidate_pool_size"])
    parser.add_argument("--access_guard_eta", type=float, default=d["access_guard_eta"])
    parser.add_argument("--access_delay_guard", type=float, default=d["access_delay_guard"])
    parser.add_argument("--w_access", type=float, default=d["w_access"])
    parser.add_argument("--w_fronthaul", type=float, default=d["w_fronthaul"])
    parser.add_argument("--w_load", type=float, default=d["w_load"])

    parser.add_argument("--reward_energy_weight", type=float, default=d["reward_energy_weight"])
    parser.add_argument("--reward_delay_weight", type=float, default=d["reward_delay_weight"])
    parser.add_argument("--delay_under_weight", type=float, default=d["delay_under_weight"])
    parser.add_argument("--delay_over_weight", type=float, default=d["delay_over_weight"])
    parser.add_argument("--energy_ref_j", type=float, default=d["energy_ref_j"])
    parser.add_argument("--delay_cost_cap", type=float, default=d["delay_cost_cap"])

    parser.add_argument("--actor_lr", type=float, default=d["actor_lr"])
    parser.add_argument("--critic_lr", type=float, default=d["critic_lr"])
    parser.add_argument("--gamma", type=float, default=d["gamma"])
    parser.add_argument("--gae_lambda", type=float, default=d["gae_lambda"])
    parser.add_argument("--clip_epsilon", type=float, default=d["clip_epsilon"])
    parser.add_argument("--entropy_coef", type=float, default=d["entropy_coef"])
    parser.add_argument("--value_loss_coef", type=float, default=d["value_loss_coef"])
    parser.add_argument("--max_grad_norm", type=float, default=d["max_grad_norm"])
    parser.add_argument("--hidden_dim", type=int, default=d["hidden_dim"])
    parser.add_argument("--n_hidden", type=int, default=d["n_hidden"])
    parser.add_argument("--log_std_init", type=float, default=d["log_std_init"])
    parser.add_argument("--mini_batch_size", type=int, default=d["mini_batch_size"])
    parser.add_argument("--ppo_epochs", type=int, default=d["ppo_epochs"])
    parser.add_argument("--proposal_log_train_behavior", action="store_true", default=d["proposal_log_train_behavior"])

    parser.add_argument("--constrained_energy_ref_j", type=float, default=d["constrained_energy_ref_j"])
    parser.add_argument("--target_timeout_rate", type=float, default=d["target_timeout_rate"])
    parser.add_argument(
        "--timeout_cost_mode",
        type=str,
        default=d["timeout_cost_mode"],
        choices=["excess", "event", "mixed", "sigmoid"],
        help="Timeout cost type for constrained MAPPO.",
    )
    parser.add_argument(
        "--timeout_event_weight",
        type=float,
        default=d["timeout_event_weight"],
        help="Weight of binary timeout event I[T>D] in mixed timeout cost.",
    )
    parser.add_argument(
        "--timeout_violation_weight",
        type=float,
        default=d["timeout_violation_weight"],
        help="Weight of excess violation max(T/D-1,0) in timeout cost.",
    )
    parser.add_argument(
        "--timeout_margin_ratio",
        type=float,
        default=d["timeout_margin_ratio"],
        help="Safety margin ratio before deadline. 0.05 means margin cost starts at T/D>0.95.",
    )
    parser.add_argument(
        "--timeout_margin_weight",
        type=float,
        default=d["timeout_margin_weight"],
        help="Weight of near-deadline margin cost.",
    )
    parser.add_argument(
        "--timeout_sigmoid_k",
        type=float,
        default=d["timeout_sigmoid_k"],
        help="Sharpness of sigmoid timeout cost.",
    )
    parser.add_argument(
        "--edge_bottleneck_weight",
        type=float,
        default=d["edge_bottleneck_weight"],
        help="Weight for edge-path timeout when local branch still has slack.",
    )
    parser.add_argument("--lambda_timeout_init", type=float, default=d["lambda_timeout_init"])
    parser.add_argument("--lambda_timeout_lr", type=float, default=d["lambda_timeout_lr"])
    parser.add_argument("--lambda_max", type=float, default=d["lambda_max"])

    parser.add_argument("--baseline_reward_energy_weight", type=float, default=d["baseline_reward_energy_weight"])
    parser.add_argument("--baseline_reward_delay_weight", type=float, default=d["baseline_reward_delay_weight"])
    parser.add_argument("--baseline_timeout_event_weight", type=float, default=d["baseline_timeout_event_weight"])
    parser.add_argument("--baseline_timeout_violation_weight", type=float, default=d["baseline_timeout_violation_weight"])
    parser.add_argument("--baseline_delay_cost_cap", type=float, default=d["baseline_delay_cost_cap"])
    parser.add_argument("--baseline_local_violation_weight", type=float, default=d["baseline_local_violation_weight"])
    parser.add_argument("--baseline_edge_violation_weight", type=float, default=d["baseline_edge_violation_weight"])

    parser.add_argument("--hmadrl_madqn_lr", type=float, default=d["hmadrl_madqn_lr"])
    parser.add_argument("--hmadrl_madqn_gamma", type=float, default=d["hmadrl_madqn_gamma"])
    parser.add_argument("--hmadrl_madqn_epsilon_start", type=float, default=d["hmadrl_madqn_epsilon_start"])
    parser.add_argument("--hmadrl_madqn_epsilon_end", type=float, default=d["hmadrl_madqn_epsilon_end"])
    parser.add_argument("--hmadrl_madqn_epsilon_decay", type=float, default=d["hmadrl_madqn_epsilon_decay"])
    parser.add_argument("--hmadrl_madqn_replay_size", type=int, default=d["hmadrl_madqn_replay_size"])
    parser.add_argument("--hmadrl_madqn_batch_size", type=int, default=d["hmadrl_madqn_batch_size"])
    parser.add_argument("--hmadrl_mappo_lr", type=float, default=d["hmadrl_mappo_lr"])
    parser.add_argument("--hmadrl_mappo_epochs", type=int, default=d["hmadrl_mappo_epochs"])
    parser.add_argument("--hmadrl_entropy_coef", type=float, default=d["hmadrl_entropy_coef"])
    parser.add_argument("--hmadrl_edge_path_weight", type=float, default=d["hmadrl_edge_path_weight"])
    parser.add_argument("--hmadrl_offload_anchor_value", type=float, default=d["hmadrl_offload_anchor_value"])
    parser.add_argument("--hmadrl_offload_anchor_coef", type=float, default=d["hmadrl_offload_anchor_coef"])
    parser.add_argument("--hmadrl_offload_max", type=float, default=d["hmadrl_offload_max"])
    parser.add_argument("--hmadrl_server_proxy_weight", type=float, default=d["hmadrl_server_proxy_weight"])
    parser.add_argument("--hmadrl_server_capacity_weight", type=float, default=d["hmadrl_server_capacity_weight"])
    parser.add_argument("--hmadrl_server_load_balance_weight", type=float, default=d["hmadrl_server_load_balance_weight"])
    parser.add_argument("--hmadrl_eval_episodes", type=int, default=d["hmadrl_eval_episodes"])
    parser.add_argument("--hmadrl_eval_interval", type=int, default=d["hmadrl_eval_interval"])
    parser.add_argument("--hmadrl_log_train_behavior", action="store_true", default=d["hmadrl_log_train_behavior"])

    parser.add_argument("--dap_ddpg_server_x", type=float, default=d["dap_ddpg_server_x"])
    parser.add_argument("--dap_ddpg_server_y", type=float, default=d["dap_ddpg_server_y"])
    parser.add_argument("--dap_ddpg_total_cpu_hz", type=float, default=d["dap_ddpg_total_cpu_hz"])
    parser.add_argument("--dap_ddpg_total_cpu_fraction", type=float, default=d["dap_ddpg_total_cpu_fraction"])
    parser.add_argument("--dap_ddpg_fixed_tx_power_watt", type=float, default=d["dap_ddpg_fixed_tx_power_watt"])
    parser.add_argument("--dap_ddpg_actor_lr", type=float, default=d["dap_ddpg_actor_lr"])
    parser.add_argument("--dap_ddpg_critic_lr", type=float, default=d["dap_ddpg_critic_lr"])
    parser.add_argument("--dap_ddpg_gamma", type=float, default=d["dap_ddpg_gamma"])
    parser.add_argument("--dap_ddpg_tau", type=float, default=d["dap_ddpg_tau"])
    parser.add_argument("--dap_ddpg_batch_size", type=int, default=d["dap_ddpg_batch_size"])
    parser.add_argument("--dap_ddpg_replay_size", type=int, default=d["dap_ddpg_replay_size"])
    parser.add_argument("--dap_ddpg_warmup_steps", type=int, default=d["dap_ddpg_warmup_steps"])
    parser.add_argument("--dap_ddpg_per_alpha", type=float, default=d["dap_ddpg_per_alpha"])
    parser.add_argument("--dap_ddpg_per_beta_start", type=float, default=d["dap_ddpg_per_beta_start"])
    parser.add_argument("--dap_ddpg_per_beta_frames", type=int, default=d["dap_ddpg_per_beta_frames"])
    parser.add_argument("--dap_ddpg_diffusion_steps", type=int, default=d["dap_ddpg_diffusion_steps"])
    parser.add_argument("--dap_ddpg_diffusion_noise_scale", type=float, default=d["dap_ddpg_diffusion_noise_scale"])
    parser.add_argument("--dap_ddpg_diffusion_lr", type=float, default=d["dap_ddpg_diffusion_lr"])
    parser.add_argument("--dap_ddpg_cpu_alloc_floor_mix", type=float, default=d["dap_ddpg_cpu_alloc_floor_mix"])
    parser.add_argument("--dap_ddpg_policy_delay", type=int, default=d["dap_ddpg_policy_delay"])
    parser.add_argument("--dap_ddpg_disable_updates", action="store_true", default=d["dap_ddpg_disable_updates"])
    parser.add_argument("--dap_ddpg_uniform_cpu_alloc", action="store_true", default=d["dap_ddpg_uniform_cpu_alloc"])
    parser.add_argument("--dap_ddpg_eval_episodes", type=int, default=d["dap_ddpg_eval_episodes"])
    parser.add_argument("--dap_ddpg_eval_interval", type=int, default=d["dap_ddpg_eval_interval"])
    parser.add_argument("--dap_ddpg_log_train_behavior", action="store_true", default=d["dap_ddpg_log_train_behavior"])
    parser.add_argument("--dap_ddpg_local_safety_coef", type=float, default=d["dap_ddpg_local_safety_coef"])
    parser.add_argument("--dap_ddpg_offload_anchor_coef", type=float, default=d["dap_ddpg_offload_anchor_coef"])
    parser.add_argument("--dap_ddpg_offload_anchor_value", type=float, default=d["dap_ddpg_offload_anchor_value"])
    parser.add_argument(
        "--dap_ddpg_cpu_prior_mode",
        type=str,
        choices=["uniform", "demand"],
        default=d["dap_ddpg_cpu_prior_mode"],
    )
    parser.add_argument("--dap_ddpg_cpu_residual_weight", type=float, default=d["dap_ddpg_cpu_residual_weight"])

    parser.add_argument("--heuristic_total_episodes", type=int, default=d["heuristic_total_episodes"])
    parser.add_argument("--mappo_discrete_lr", type=float, default=d["mappo_discrete_lr"])
    parser.add_argument("--mappo_discrete_critic_lr", type=float, default=d["mappo_discrete_critic_lr"])
    parser.add_argument("--mappo_discrete_gamma", type=float, default=d["mappo_discrete_gamma"])
    parser.add_argument("--mappo_discrete_gae_lambda", type=float, default=d["mappo_discrete_gae_lambda"])
    parser.add_argument("--mappo_discrete_clip_epsilon", type=float, default=d["mappo_discrete_clip_epsilon"])
    parser.add_argument("--mappo_discrete_entropy_coef", type=float, default=d["mappo_discrete_entropy_coef"])
    parser.add_argument("--mappo_discrete_entropy_target_frac", type=float, default=d["mappo_discrete_entropy_target_frac"])
    parser.add_argument("--mappo_discrete_entropy_target_coef", type=float, default=d["mappo_discrete_entropy_target_coef"])
    parser.add_argument("--mappo_discrete_temperature", type=float, default=d["mappo_discrete_temperature"])
    parser.add_argument("--mappo_discrete_logit_clip", type=float, default=d["mappo_discrete_logit_clip"])
    parser.add_argument("--mappo_discrete_value_loss_coef", type=float, default=d["mappo_discrete_value_loss_coef"])
    parser.add_argument("--mappo_discrete_ppo_epochs", type=int, default=d["mappo_discrete_ppo_epochs"])
    parser.add_argument("--mappo_discrete_mini_batch_size", type=int, default=d["mappo_discrete_mini_batch_size"])
    parser.add_argument("--mappo_eval_episodes", type=int, default=d["mappo_eval_episodes"])
    parser.add_argument("--mappo_eval_interval", type=int, default=d["mappo_eval_interval"])
    parser.add_argument("--mappo_eval_mode", type=str, choices=["sample", "greedy"], default=d["mappo_eval_mode"])
    parser.add_argument("--mappo_log_train_behavior", action="store_true", default=d["mappo_log_train_behavior"])
    parser.add_argument("--mappo_continuous_cpu_residual_weight", type=float, default=d["mappo_continuous_cpu_residual_weight"])
    parser.add_argument("--cellular_lr", type=float, default=d["cellular_lr"])
    parser.add_argument("--cellular_critic_lr", type=float, default=d["cellular_critic_lr"])
    parser.add_argument("--cellular_entropy_coef", type=float, default=d["cellular_entropy_coef"])
    parser.add_argument("--cellular_ppo_epochs", type=int, default=d["cellular_ppo_epochs"])
    parser.add_argument("--cellular_mini_batch_size", type=int, default=d["cellular_mini_batch_size"])
    parser.add_argument("--cellular_access_rule", type=str, choices=["nearest"], default=d["cellular_access_rule"])
    return parser


def build_env_config(args) -> EnvConfig:
    cycles_per_bit = float(args.cycles_per_bit)
    deadline_s = float(args.deadline_s)
    return EnvConfig(
        seed=int(args.seed),
        num_vehicles=int(args.num_vehicles),
        num_uavs=int(args.num_uavs),
        num_steps_per_episode=int(args.steps_per_episode),
        area_length_m=float(args.area_length),
        area_width_m=float(args.area_width),
        uav_altitude_m=float(args.uav_altitude_m),
        uav_grid_cols=int(args.uav_grid_cols),
        n_serving_uavs=int(args.n_serving_uavs),
        max_vehicles_per_uav=int(args.max_vehicles_per_uav),
        total_bandwidth_hz=float(args.total_bandwidth_hz),
        backhaul_bw_hz=float(args.backhaul_bw_hz),
        veh_cpu_freq_max_hz=float(args.veh_cpu_freq_max_hz),
        tx_power_max_watt=float(args.tx_power_max_watt),
        vehicle_tx_circuit_power_watt=float(args.vehicle_tx_circuit_power_watt),
        vehicle_local_circuit_power_watt=float(args.vehicle_local_circuit_power_watt),
        tx_power_amplifier_coef=float(args.tx_power_amplifier_coef),
        edge_cpu_freqs_hz=parse_freqs(args.edge_cpu_freqs_hz),
        edge_cpu_positions=parse_positions(args.edge_cpu_positions),
        edge_cpu_min_alloc_hz=float(args.edge_cpu_min_alloc_hz),
        task_size_min_bits=float(args.task_size_min_kb) * 1024.0 * 8.0,
        task_size_max_bits=float(args.task_size_max_kb) * 1024.0 * 8.0,
        cycles_per_bit_min=cycles_per_bit,
        cycles_per_bit_max=cycles_per_bit,
        deadline_min_s=deadline_s,
        deadline_max_s=deadline_s,
        candidate_pool_size=int(args.candidate_pool_size),
        access_guard_eta=float(args.access_guard_eta),
        access_delay_guard=float(args.access_delay_guard),
        w_access=float(args.w_access),
        w_fronthaul=float(args.w_fronthaul),
        w_load=float(args.w_load),
        reward_energy_weight=float(args.reward_energy_weight),
        reward_delay_weight=float(args.reward_delay_weight),
        delay_under_weight=float(args.delay_under_weight),
        delay_over_weight=float(args.delay_over_weight),
        energy_ref_j=float(args.energy_ref_j),
        delay_cost_cap=float(args.delay_cost_cap),
        uav_antennas=int(args.uav_antennas),
        access_receiver=str(args.access_receiver),
        access_mode="hd_cellfree_uplink",
        hd_ul_fraction=float(args.hd_ul_fraction),
        channel_small_fading=bool(args.channel_small_fading),
        rician_k_factor=float(args.rician_k_factor),
        ul_overhead_ratio=float(args.ul_overhead_ratio),
        fronthaul_mode=str(args.fronthaul_mode),
    )
