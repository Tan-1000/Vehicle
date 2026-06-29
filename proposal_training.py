"""Unified proposal training loop and CSV metrics for D2."""

from __future__ import annotations

import csv
import os
import random
from datetime import datetime
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch

from .config import build_env_config
from .constrained_mappo import ConstrainedMAPPO, ConstrainedRolloutBuffer, CostCritic
from .env import CleanUCMECEnv
from .mappo import Critic, ServerConditionedHybridActor


_EPS = 1e-12


def safe_mean(x, default=0.0) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.mean(arr))


def safe_std(x, default=0.0) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.std(arr))


def safe_percentile(x, q, default=np.nan) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.percentile(arr, q))


def safe_corr(x, y, default=np.nan) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float(default)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float(default)
    return float(np.corrcoef(x, y)[0, 1])


def info_vector(info: Dict[str, np.ndarray], key: str, length: int, default=np.nan, aliases=()) -> np.ndarray:
    for name in (key, *aliases):
        if name in info:
            arr = np.asarray(info[name], dtype=float).reshape(-1)
            if arr.size == length:
                return arr
            if arr.size == 1:
                return np.full(length, float(arr[0]), dtype=float)
    return np.full(length, float(default), dtype=float)


def scale_raw_action(raw: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    return low + 0.5 * (raw + 1.0) * (high - low)


def set_global_seed(seed: int):
    np.random.seed(int(seed))
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def select_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def make_result_tag(args) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    deadline_ms = int(round(float(args.deadline_s) * 1000.0))
    return (
        f"veh{int(args.num_vehicles)}_uav{int(args.num_uavs)}_"
        f"cluster{int(args.n_serving_uavs)}_ddl{deadline_ms}ms_{stamp}"
    )


def output_csv_path(args, project_root: str, tag: str) -> str:
    output_dir = os.path.abspath(os.path.join(project_root, str(args.output_dir)))
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, f"{tag}.csv")


def server_action_diagnostics(info: Dict[str, np.ndarray], edge_cpu_count: int) -> Dict[str, float]:
    edge_cpu = np.asarray(info["edge_cpu"], dtype=int).reshape(-1)
    offload = np.asarray(info["offload_ratio"], dtype=float).reshape(-1)
    tx_power = np.asarray(info["tx_power_w"], dtype=float).reshape(-1)
    total = max(int(edge_cpu.size), 1)
    out: Dict[str, float] = {}
    util = np.asarray(info.get("edge_cpu_utilization", []), dtype=float).reshape(-1)
    for k in range(int(edge_cpu_count)):
        selected = edge_cpu == k
        out[f"server_select_ratio_{k}"] = float(np.sum(selected) / total)
        out[f"server_offload_mean_{k}"] = safe_mean(offload[selected], np.nan)
        out[f"server_tx_power_mean_{k}"] = safe_mean(tx_power[selected], np.nan)
        out[f"server_cpu_utilization_{k}"] = float(util[k]) if k < util.size else np.nan
    return out


def compute_timeout_cost_components(info, args):
    """Return dense timeout cost while preserving true timeout event diagnostics."""
    total_delay = np.asarray(info["T_total"], dtype=float).reshape(-1)
    n = int(total_delay.size)
    if "deadline_s" in info:
        deadline = np.asarray(info["deadline_s"], dtype=float).reshape(-1)
    elif "deadline" in info:
        deadline = np.asarray(info["deadline"], dtype=float).reshape(-1)
    else:
        deadline = np.full_like(total_delay, float(args.deadline_s), dtype=float)

    delay_ratio = total_delay / np.maximum(deadline, _EPS)
    timeout_event = (delay_ratio > 1.0).astype(np.float32)
    timeout_excess = np.maximum(0.0, delay_ratio - 1.0).astype(np.float32)
    if "T_edge_path" in info:
        edge_path = np.asarray(info["T_edge_path"], dtype=float).reshape(-1)
    else:
        edge_path = (
            info_vector(info, "T_trans", n, default=0.0)
            + info_vector(info, "T_fronthaul", n, default=0.0)
            + info_vector(info, "T_edge_compute", n, default=0.0)
        )
    local_delay = info_vector(info, "T_local", n, default=0.0)
    edge_path_ratio = edge_path / np.maximum(deadline, _EPS)
    local_ratio = local_delay / np.maximum(deadline, _EPS)
    edge_bottleneck_excess = np.maximum(edge_path_ratio - 1.0, 0.0)
    local_slack_factor = np.maximum(1.0 - local_ratio, 0.0)
    edge_bottleneck_cost = (edge_bottleneck_excess * local_slack_factor).astype(np.float32)

    margin_ratio = float(args.timeout_margin_ratio)
    margin_ratio = min(max(margin_ratio, 1e-6), 0.99)
    margin_threshold = 1.0 - margin_ratio
    timeout_margin = (delay_ratio - margin_threshold) / margin_ratio
    timeout_margin = np.clip(timeout_margin, 0.0, 1.0).astype(np.float32)

    mode = str(args.timeout_cost_mode).lower()
    if mode == "excess":
        timeout_cost = timeout_excess
    elif mode == "event":
        timeout_cost = timeout_event
    elif mode == "mixed":
        timeout_cost = (
            float(args.timeout_event_weight) * timeout_event
            + float(args.timeout_violation_weight) * timeout_excess
            + float(args.timeout_margin_weight) * timeout_margin
            + float(args.edge_bottleneck_weight) * edge_bottleneck_cost
        ).astype(np.float32)
    elif mode == "sigmoid":
        k = float(getattr(args, "timeout_sigmoid_k", 30.0))
        timeout_cost = 1.0 / (1.0 + np.exp(-k * (delay_ratio - 1.0)))
        timeout_cost = timeout_cost.astype(np.float32)
    else:
        raise ValueError(f"Unsupported timeout_cost_mode: {mode}")

    return {
        "delay_ratio": delay_ratio.astype(np.float32),
        "deadline_slack": (deadline - total_delay).astype(np.float32),
        "edge_path_ratio": edge_path_ratio.astype(np.float32),
        "local_ratio": local_ratio.astype(np.float32),
        "edge_bottleneck_cost": edge_bottleneck_cost.astype(np.float32),
        "timeout_event": timeout_event.astype(np.float32),
        "timeout_excess": timeout_excess.astype(np.float32),
        "timeout_margin": timeout_margin.astype(np.float32),
        "timeout_cost": timeout_cost.astype(np.float32),
    }


def action_distribution_diagnostics(info: Dict[str, np.ndarray]) -> Dict[str, float]:
    offload = np.asarray(info["offload_ratio"], dtype=float).reshape(-1)
    tx_power = np.asarray(info["tx_power_w"], dtype=float).reshape(-1)
    active = np.asarray(info.get("active_mask", offload > 1e-6), dtype=bool).reshape(-1)
    if active.size != offload.size:
        active = offload > 1e-6

    out: Dict[str, float] = {
        "offload_ratio_std": safe_std(offload),
        "tx_power_std": safe_std(tx_power),
        "active_tx_power_std": safe_std(tx_power[active]),
    }
    for q in (10, 25, 50, 75, 90):
        out[f"offload_ratio_p{q}"] = safe_percentile(offload, q)
        out[f"tx_power_p{q}"] = safe_percentile(tx_power, q)
    for q in (10, 50, 90):
        out[f"active_tx_power_p{q}"] = safe_percentile(tx_power[active], q)
    return out


def timeout_slice_diagnostics(info: Dict[str, np.ndarray]) -> Dict[str, float]:
    total_delay = np.asarray(info["T_total"], dtype=float).reshape(-1)
    n = int(total_delay.size)
    timeout_mask = np.asarray(info["timeout_mask"], dtype=bool).reshape(-1)
    if timeout_mask.size != n:
        timeout_mask = np.zeros(n, dtype=bool)
    success_mask = ~timeout_mask

    deadline = info_vector(info, "deadline_s", n, aliases=("deadline",))
    delay_ratio = total_delay / np.maximum(deadline, _EPS)
    deadline_slack = deadline - total_delay
    task_size = info_vector(info, "task_size_bits", n, aliases=("task_size", "size_bits"))
    cycles = info_vector(info, "cycles", n)
    offload = info_vector(info, "offload_ratio", n)
    tx_power = info_vector(info, "tx_power_w", n)
    access_rate_mbps = info_vector(info, "access_rate_bps", n) / 1e6
    t_local = info_vector(info, "T_local", n)
    t_trans = info_vector(info, "T_trans", n)
    t_edge = info_vector(info, "T_edge_compute", n)
    t_front = info_vector(info, "T_fronthaul", n)
    edge_path = info_vector(info, "T_edge_path", n, default=np.nan)
    if not np.any(np.isfinite(edge_path)):
        edge_path = t_trans + t_front + t_edge
    edge_path_ratio = edge_path / np.maximum(deadline, _EPS)
    local_ratio = t_local / np.maximum(deadline, _EPS)
    edge_bottleneck_cost = np.maximum(edge_path_ratio - 1.0, 0.0) * np.maximum(1.0 - local_ratio, 0.0)

    out: Dict[str, float] = {
        "timeout_count": float(np.sum(timeout_mask)),
        "edge_path_ratio_mean": safe_mean(edge_path_ratio, np.nan),
        "edge_path_ratio_p90": safe_percentile(edge_path_ratio, 90),
        "edge_path_ratio_p95": safe_percentile(edge_path_ratio, 95),
        "edge_path_ratio_p99": safe_percentile(edge_path_ratio, 99),
        "local_ratio_mean": safe_mean(local_ratio, np.nan),
        "local_ratio_p90": safe_percentile(local_ratio, 90),
        "local_ratio_p95": safe_percentile(local_ratio, 95),
        "edge_bottleneck_cost": safe_mean(edge_bottleneck_cost, np.nan),
        "edge_bottleneck_cost_mean": safe_mean(edge_bottleneck_cost, np.nan),
        "timeout_edge_bottleneck_cost_mean": safe_mean(edge_bottleneck_cost[timeout_mask], np.nan),
        "success_edge_bottleneck_cost_mean": safe_mean(edge_bottleneck_cost[success_mask], np.nan),
    }

    def add_slice(prefix: str, mask: np.ndarray, include_timeout_only: bool = False):
        out[f"{prefix}_task_size_mean"] = safe_mean(task_size[mask], np.nan)
        out[f"{prefix}_cycles_mean"] = safe_mean(cycles[mask], np.nan)
        if include_timeout_only:
            out[f"{prefix}_deadline_mean"] = safe_mean(deadline[mask], np.nan)
        out[f"{prefix}_T_total_mean"] = safe_mean(total_delay[mask], np.nan)
        out[f"{prefix}_T_local_mean"] = safe_mean(t_local[mask], np.nan)
        out[f"{prefix}_T_trans_mean"] = safe_mean(t_trans[mask], np.nan)
        out[f"{prefix}_T_edge_mean"] = safe_mean(t_edge[mask], np.nan)
        if include_timeout_only:
            out[f"{prefix}_T_front_mean"] = safe_mean(t_front[mask], np.nan)
        out[f"{prefix}_offload_ratio_mean"] = safe_mean(offload[mask], np.nan)
        if include_timeout_only:
            out[f"{prefix}_offload_ratio_std"] = safe_std(offload[mask], np.nan)
        out[f"{prefix}_tx_power_mean"] = safe_mean(tx_power[mask], np.nan)
        if include_timeout_only:
            out[f"{prefix}_tx_power_std"] = safe_std(tx_power[mask], np.nan)
        out[f"{prefix}_access_rate_mbps_mean"] = safe_mean(access_rate_mbps[mask], np.nan)
        out[f"{prefix}_delay_ratio_mean"] = safe_mean(delay_ratio[mask], np.nan)

    add_slice("timeout", timeout_mask, include_timeout_only=True)
    out["timeout_edge_path_ratio_mean"] = safe_mean(edge_path_ratio[timeout_mask], np.nan)
    out["timeout_edge_path_ratio_p50"] = safe_percentile(edge_path_ratio[timeout_mask], 50)
    out["timeout_edge_path_ratio_p90"] = safe_percentile(edge_path_ratio[timeout_mask], 90)
    out["timeout_edge_path_ratio_p95"] = safe_percentile(edge_path_ratio[timeout_mask], 95)
    out["timeout_local_ratio_mean"] = safe_mean(local_ratio[timeout_mask], np.nan)
    out["timeout_local_ratio_p50"] = safe_percentile(local_ratio[timeout_mask], 50)
    out["timeout_local_ratio_p90"] = safe_percentile(local_ratio[timeout_mask], 90)
    out["timeout_local_ratio_p95"] = safe_percentile(local_ratio[timeout_mask], 95)
    out["timeout_delay_ratio_p50"] = safe_percentile(delay_ratio[timeout_mask], 50)
    out["timeout_delay_ratio_p90"] = safe_percentile(delay_ratio[timeout_mask], 90)
    out["timeout_delay_ratio_p95"] = safe_percentile(delay_ratio[timeout_mask], 95)
    out["timeout_deadline_slack_mean"] = safe_mean(deadline_slack[timeout_mask], np.nan)

    add_slice("success", success_mask, include_timeout_only=False)
    return out


def server_timeout_diagnostics(info: Dict[str, np.ndarray], edge_cpu_count: int) -> Dict[str, float]:
    edge_cpu = np.asarray(info["edge_cpu"], dtype=int).reshape(-1)
    n = int(edge_cpu.size)
    timeout_mask = np.asarray(info["timeout_mask"], dtype=bool).reshape(-1)
    if timeout_mask.size != n:
        timeout_mask = np.zeros(n, dtype=bool)
    total_delay = info_vector(info, "T_total", n)
    t_edge = info_vector(info, "T_edge_compute", n)
    timeout_total = max(int(np.sum(timeout_mask)), 1)
    success_mask = ~timeout_mask
    success_total = max(int(np.sum(success_mask)), 1)

    out: Dict[str, float] = {}
    for k in range(int(edge_cpu_count)):
        selected = edge_cpu == k
        selected_timeout = selected & timeout_mask
        selected_success = selected & success_mask
        out[f"timeout_server_ratio_{k}"] = (
            float(np.sum(selected_timeout) / timeout_total) if np.any(timeout_mask) else np.nan
        )
        out[f"success_server_ratio_{k}"] = (
            float(np.sum(selected_success) / success_total) if np.any(success_mask) else np.nan
        )
        out[f"server_delay_mean_{k}"] = safe_mean(total_delay[selected], np.nan)
        out[f"server_timeout_rate_{k}"] = safe_mean(timeout_mask[selected].astype(float), np.nan)
        out[f"server_T_edge_mean_{k}"] = safe_mean(t_edge[selected], np.nan)
    return out


def state_action_correlation_diagnostics(info: Dict[str, np.ndarray]) -> Dict[str, float]:
    offload = np.asarray(info["offload_ratio"], dtype=float).reshape(-1)
    n = int(offload.size)
    tx_power = info_vector(info, "tx_power_w", n)
    deadline = info_vector(info, "deadline_s", n, aliases=("deadline",))
    total_delay = info_vector(info, "T_total", n)
    delay_ratio = total_delay / np.maximum(deadline, _EPS)

    task_size = info_vector(info, "task_size_bits", n, aliases=("task_size", "size_bits"))
    cycles = info_vector(info, "cycles", n)
    t_local = info_vector(info, "T_local", n)
    t_trans = info_vector(info, "T_trans", n)
    t_front = info_vector(info, "T_fronthaul", n, default=0.0)
    t_edge = info_vector(info, "T_edge_compute", n, default=0.0)
    edge_path = info_vector(info, "T_edge_path", n, default=np.nan)
    if not np.any(np.isfinite(edge_path)):
        edge_path = t_trans + t_front + t_edge
    edge_path_ratio = edge_path / np.maximum(deadline, _EPS)
    local_ratio = t_local / np.maximum(deadline, _EPS)
    access_rate = info_vector(info, "access_rate_bps", n)

    return {
        "corr_task_size_offload": safe_corr(task_size, offload),
        "corr_cycles_offload": safe_corr(cycles, offload),
        "corr_T_local_offload": safe_corr(t_local, offload),
        "corr_deadline_offload": safe_corr(deadline, offload),
        "corr_access_rate_offload": safe_corr(access_rate, offload),
        "corr_edge_path_ratio_offload": safe_corr(edge_path_ratio, offload),
        "corr_local_ratio_offload": safe_corr(local_ratio, offload),
        "corr_delay_ratio_offload": safe_corr(delay_ratio, offload),
        "corr_task_size_tx_power": safe_corr(task_size, tx_power),
        "corr_cycles_tx_power": safe_corr(cycles, tx_power),
        "corr_access_rate_tx_power": safe_corr(access_rate, tx_power),
        "corr_T_trans_tx_power": safe_corr(t_trans, tx_power),
        "corr_delay_ratio_tx_power": safe_corr(delay_ratio, tx_power),
    }


def summarize_info(info: Dict[str, np.ndarray], env_reward: np.ndarray) -> Dict[str, float]:
    reward = np.asarray(env_reward, dtype=float).reshape(-1)
    timeout = np.asarray(info["timeout_mask"], dtype=float).reshape(-1)
    total_delay = np.asarray(info["T_total"], dtype=float).reshape(-1)
    energy = np.asarray(info["energy_j"], dtype=float).reshape(-1)
    tx_energy = np.asarray(info["E_tx_j"], dtype=float).reshape(-1)
    tx_radiated_energy = np.asarray(info.get("E_tx_radiated_j", 0.0), dtype=float).reshape(-1)
    tx_circuit_energy = np.asarray(info.get("E_tx_circuit_j", 0.0), dtype=float).reshape(-1)
    local_energy = np.asarray(info["E_local_j"], dtype=float).reshape(-1)
    offload = np.asarray(info["offload_ratio"], dtype=float).reshape(-1)
    tx_power = np.asarray(info["tx_power_w"], dtype=float).reshape(-1)
    active = offload > 1e-6
    t_local = np.asarray(info["T_local"], dtype=float).reshape(-1)
    t_ul_payload = np.asarray(info.get("T_ul_payload", 0.0), dtype=float).reshape(-1)
    t_trans = np.asarray(info["T_trans"], dtype=float).reshape(-1)
    t_ul_overhead = np.asarray(info.get("T_ul_overhead_delay", 0.0), dtype=float).reshape(-1)
    t_backhaul = np.asarray(info["T_fronthaul"], dtype=float).reshape(-1)
    t_edge = np.asarray(info["T_edge_compute"], dtype=float).reshape(-1)
    fronthaul_mode = str(info.get("fronthaul_mode", ""))
    if fronthaul_mode == "pdf_ideal":
        selected_front_rate_mbps = -1.0
    else:
        selected_front_rate_mbps = safe_mean(info.get("selected_front_rate_bps", 0.0)) / 1e6

    out = {
        "fronthaul_mode": fronthaul_mode,
        "ul_overhead_ratio": float(info.get("ul_overhead_ratio", 0.0)),
        "tx_power_amplifier_coef": float(info.get("tx_power_amplifier_coef", 1.0)),
        "reward": safe_mean(reward),
        "env_return": float(np.sum(reward[np.isfinite(reward)])),
        "team_reward": safe_mean(reward),
        "timeout_rate": safe_mean(timeout),
        "delay_s": safe_mean(total_delay),
        "mean_delay": safe_mean(total_delay),
        "energy_j": safe_mean(energy),
        "mean_vehicle_energy_j": safe_mean(energy),
        "E_tx_j": safe_mean(tx_energy),
        "mean_tx_energy_j": safe_mean(tx_energy),
        "mean_tx_radiated_energy_j": safe_mean(tx_radiated_energy),
        "mean_tx_circuit_energy_j": safe_mean(tx_circuit_energy),
        "E_local_j": safe_mean(local_energy),
        "mean_local_energy_j": safe_mean(local_energy),
        "offload_ratio": safe_mean(offload),
        "mean_offload_ratio": safe_mean(offload),
        "tx_power_w": safe_mean(tx_power),
        "mean_active_tx_power": safe_mean(tx_power[active]) if np.any(active) else 0.0,
        "T_local_s": safe_mean(t_local),
        "mean_T_local": safe_mean(t_local),
        "T_ul_payload_s": safe_mean(t_ul_payload),
        "mean_T_ul_payload": safe_mean(t_ul_payload),
        "T_trans_s": safe_mean(t_trans),
        "mean_T_trans": safe_mean(t_trans),
        "T_ul_overhead_delay_s": safe_mean(t_ul_overhead),
        "mean_ul_overhead_delay": safe_mean(t_ul_overhead),
        "T_fronthaul_s": safe_mean(t_backhaul),
        "mean_T_backhaul": safe_mean(t_backhaul),
        "mean_T_front": safe_mean(t_backhaul),
        "mean_selected_front_rate_mbps": selected_front_rate_mbps,
        "T_edge_compute_s": safe_mean(t_edge),
        "mean_T_edge": safe_mean(t_edge),
        "actual_delay_cost": safe_mean(info.get("delay_cost", 0.0)),
        "actual_energy_cost": safe_mean(info.get("energy_cost", 0.0)),
        "actual_cpu_shortage_cost": 0.0,
        "actual_server_load_penalty": 0.0,
        "repair_rate": 0.0,
    }
    if "access_rate_bps" in info:
        out["access_rate_mean_mbps"] = safe_mean(info["access_rate_bps"]) / 1e6
    if "access_sinr" in info:
        sinr = np.asarray(info["access_sinr"], dtype=float)
        active_sinr = sinr[active & np.isfinite(sinr)] if sinr.size == active.size else np.array([], dtype=float)
        out["access_sinr_mean_db"] = safe_mean(10.0 * np.log10(np.maximum(active_sinr, _EPS)))
    if "access_spectral_efficiency_bpshz" in info:
        se = np.asarray(info["access_spectral_efficiency_bpshz"], dtype=float)
        out["access_se_mean_bpshz"] = safe_mean(se[active]) if se.size == active.size else 0.0
    if "access_effective_bandwidth_hz" in info:
        bw = np.asarray(info["access_effective_bandwidth_hz"], dtype=float)
        out["access_effective_bw_mean_mhz"] = safe_mean(bw[active]) / 1e6 if bw.size == active.size else 0.0
    if "access_serving_antennas" in info:
        ant = np.asarray(info["access_serving_antennas"], dtype=float)
        out["access_serving_antennas_mean"] = safe_mean(ant[active]) if ant.size == active.size else 0.0
    out.update(action_distribution_diagnostics(info))
    out.update(timeout_slice_diagnostics(info))
    out.update(state_action_correlation_diagnostics(info))
    return out


def mean_episode_metrics(step_rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys: List[str] = []
    for row in step_rows:
        for key in row:
            if key not in keys and key != "step":
                keys.append(key)
    out = {}
    for key in keys:
        values = [row.get(key, np.nan) for row in step_rows]
        try:
            if key == "timeout_count":
                arr = np.asarray(values, dtype=float).reshape(-1)
                arr = arr[np.isfinite(arr)]
                out[key] = float(np.sum(arr)) if arr.size else 0.0
            else:
                out[key] = safe_mean(values, np.nan)
        except Exception:
            out[key] = values[-1] if values else ""
    return out


def make_episode_record(scheme: str, episode: int, step_rows: List[Dict[str, float]], train_stats=None) -> Dict[str, float]:
    row = {"scheme": scheme, "episode": int(episode)}
    row.update(mean_episode_metrics(step_rows))
    if train_stats:
        row.update(train_stats)
    return row


def write_unified_csv(path: str, records: Sequence[Dict[str, object]]):
    base_fields = [
        "scheme", "episode", "reward", "train_reward", "env_return", "team_reward", "timeout_rate",
        "fronthaul_mode", "ul_overhead_ratio", "tx_power_amplifier_coef",
        "mean_delay", "delay_s", "mean_vehicle_energy_j", "energy_j",
        "mean_tx_energy_j", "E_tx_j", "mean_tx_radiated_energy_j",
        "mean_tx_circuit_energy_j", "mean_local_energy_j", "E_local_j",
        "mean_offload_ratio", "offload_ratio", "mean_active_tx_power", "tx_power_w",
        "offload_ratio_std", "offload_ratio_p10", "offload_ratio_p25",
        "offload_ratio_p50", "offload_ratio_p75", "offload_ratio_p90",
        "tx_power_std", "tx_power_p10", "tx_power_p25", "tx_power_p50",
        "tx_power_p75", "tx_power_p90", "active_tx_power_std",
        "active_tx_power_p10", "active_tx_power_p50", "active_tx_power_p90",
        "server_select_ratio_0", "server_select_ratio_1", "server_select_ratio_2",
        "server_cpu_utilization_0", "server_cpu_utilization_1", "server_cpu_utilization_2",
        "server_offload_mean_0", "server_offload_mean_1", "server_offload_mean_2",
        "server_tx_power_mean_0", "server_tx_power_mean_1", "server_tx_power_mean_2",
        "timeout_server_ratio_0", "timeout_server_ratio_1", "timeout_server_ratio_2",
        "success_server_ratio_0", "success_server_ratio_1", "success_server_ratio_2",
        "server_delay_mean_0", "server_delay_mean_1", "server_delay_mean_2",
        "server_timeout_rate_0", "server_timeout_rate_1", "server_timeout_rate_2",
        "server_T_edge_mean_0", "server_T_edge_mean_1", "server_T_edge_mean_2",
        "mean_T_local", "mean_T_ul_payload", "mean_T_trans",
        "mean_ul_overhead_delay", "mean_T_front", "mean_T_backhaul",
        "mean_selected_front_rate_mbps", "mean_T_edge",
        "T_local_s", "T_ul_payload_s", "T_trans_s", "T_ul_overhead_delay_s",
        "T_fronthaul_s", "T_edge_compute_s",
        "actual_delay_cost", "actual_energy_cost", "actual_cpu_shortage_cost",
        "actual_server_load_penalty", "repair_rate", "train_energy_reward",
        "cost_timeout", "lambda_timeout", "target_timeout_rate",
        "timeout_cost_mode", "timeout_event_weight", "timeout_violation_weight",
        "timeout_margin_ratio", "timeout_margin_weight", "edge_bottleneck_weight",
        "cost_timeout_event", "cost_timeout_excess", "cost_timeout_margin",
        "edge_bottleneck_cost", "edge_bottleneck_cost_mean",
        "edge_path_ratio_mean", "edge_path_ratio_p90", "edge_path_ratio_p95",
        "edge_path_ratio_p99", "local_ratio_mean", "local_ratio_p90",
        "local_ratio_p95", "delay_ratio_mean",
        "delay_ratio_p90", "delay_ratio_p95", "delay_ratio_p99",
        "deadline_slack_mean", "deadline_slack_p05",
        "timeout_count", "timeout_task_size_mean", "timeout_cycles_mean",
        "timeout_deadline_mean", "timeout_T_total_mean", "timeout_T_local_mean",
        "timeout_T_trans_mean", "timeout_T_edge_mean", "timeout_T_front_mean",
        "timeout_offload_ratio_mean", "timeout_offload_ratio_std",
        "timeout_tx_power_mean", "timeout_tx_power_std",
        "timeout_access_rate_mbps_mean", "timeout_delay_ratio_mean",
        "timeout_delay_ratio_p50", "timeout_delay_ratio_p90",
        "timeout_delay_ratio_p95", "timeout_deadline_slack_mean",
        "timeout_edge_path_ratio_mean", "timeout_edge_path_ratio_p50",
        "timeout_edge_path_ratio_p90", "timeout_edge_path_ratio_p95",
        "timeout_local_ratio_mean", "timeout_local_ratio_p50",
        "timeout_local_ratio_p90", "timeout_local_ratio_p95",
        "timeout_edge_bottleneck_cost_mean", "success_edge_bottleneck_cost_mean",
        "success_task_size_mean", "success_cycles_mean", "success_T_total_mean",
        "success_T_local_mean", "success_T_trans_mean", "success_T_edge_mean",
        "success_offload_ratio_mean", "success_tx_power_mean",
        "success_access_rate_mbps_mean", "success_delay_ratio_mean",
        "corr_task_size_offload", "corr_cycles_offload", "corr_T_local_offload",
        "corr_deadline_offload", "corr_access_rate_offload",
        "corr_edge_path_ratio_offload", "corr_local_ratio_offload",
        "corr_delay_ratio_offload",
        "corr_task_size_tx_power", "corr_cycles_tx_power",
        "corr_access_rate_tx_power", "corr_T_trans_tx_power",
        "corr_delay_ratio_tx_power",
        "constraint_gap_timeout", "actor_loss",
        "reward_critic_loss", "cost_critic_loss", "entropy", "cpu_entropy",
        "continuous_entropy", "cont_log_std_0", "cont_log_std_1",
    ]
    fields = list(base_fields)
    for row in records:
        for key in row:
            if key not in fields:
                fields.append(key)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def build_proposal_agent(args, env: CleanUCMECEnv, device: torch.device) -> ConstrainedMAPPO:
    num_costs = 1
    actor = ServerConditionedHybridActor(
        env.obs_dim + num_costs,
        env.action_dim,
        env.edge_cpu_count,
        hidden_dim=int(args.hidden_dim),
        n_hidden=int(args.n_hidden),
        log_std_init=float(args.log_std_init),
    )
    reward_critic = Critic(env.global_obs_dim + num_costs, hidden_dim=int(args.hidden_dim), n_hidden=int(args.n_hidden))
    cost_critic = CostCritic(
        env.global_obs_dim + num_costs,
        num_costs=num_costs,
        hidden_dim=int(args.hidden_dim),
        n_hidden=int(args.n_hidden),
    )
    return ConstrainedMAPPO(
        actor,
        reward_critic,
        cost_critic,
        actor_lr=float(args.actor_lr),
        reward_critic_lr=float(args.critic_lr),
        cost_critic_lr=float(args.critic_lr),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_epsilon=float(args.clip_epsilon),
        entropy_coef=float(args.entropy_coef),
        value_loss_coef=float(args.value_loss_coef),
        max_grad_norm=float(args.max_grad_norm),
        num_costs=num_costs,
        use_constraint_input=True,
        lambda_timeout_init=float(args.lambda_timeout_init),
        lambda_lr_timeout=float(args.lambda_timeout_lr),
        lambda_max=float(args.lambda_max),
        target_timeout_rate=float(args.target_timeout_rate),
        device=device,
    )


def print_episode(row: Dict[str, float], print_every: int, total_episodes: int):
    ep = int(row.get("episode", 0))
    if ep % max(int(print_every), 1) != 0 and ep not in {1, int(total_episodes)}:
        return
    print(
        f"{row.get('scheme', ''):<10} Ep {ep:4d} | "
        f"R {row.get('reward', 0.0):9.4f} | "
        f"TO {row.get('timeout_rate', 0.0):6.3f} | "
        f"C_TO {row.get('cost_timeout', 0.0):6.3f} | "
        f"TO_Cnt {row.get('timeout_count', 0.0):5.0f} | "
        f"OffStd {row.get('offload_ratio_std', 0.0):6.3f} | "
        f"PStd {row.get('tx_power_std', 0.0):6.3f} | "
        f"DR95 {row.get('delay_ratio_p95', 0.0):6.3f} | "
        f"Delay {row.get('mean_delay', 0.0):7.4f}s | "
        f"Energy {row.get('mean_vehicle_energy_j', 0.0):9.3e}J | "
        f"lambda_timeout {row.get('lambda_timeout', 0.0):7.3f}"
    )


def proposal_step_row(info: Dict[str, np.ndarray], env_reward: np.ndarray, args, env: CleanUCMECEnv, step: int):
    timeout_parts = compute_timeout_cost_components(info, args)
    timeout_cost = timeout_parts["timeout_cost"]
    row = summarize_info(info, env_reward)
    row.update(server_action_diagnostics(info, env.edge_cpu_count))
    row.update(server_timeout_diagnostics(info, env.edge_cpu_count))
    row.update({
        "step": step,
        "cost_timeout": safe_mean(timeout_cost),
        "timeout_cost_mode": str(args.timeout_cost_mode),
        "timeout_event_weight": float(args.timeout_event_weight),
        "timeout_violation_weight": float(args.timeout_violation_weight),
        "timeout_margin_ratio": float(args.timeout_margin_ratio),
        "timeout_margin_weight": float(args.timeout_margin_weight),
        "edge_bottleneck_weight": float(args.edge_bottleneck_weight),
        "edge_bottleneck_cost": safe_mean(timeout_parts["edge_bottleneck_cost"]),
        "edge_bottleneck_cost_mean": safe_mean(timeout_parts["edge_bottleneck_cost"]),
        "cost_timeout_event": safe_mean(timeout_parts["timeout_event"]),
        "cost_timeout_excess": safe_mean(timeout_parts["timeout_excess"]),
        "cost_timeout_margin": safe_mean(timeout_parts["timeout_margin"]),
        "edge_path_ratio_mean": safe_mean(timeout_parts["edge_path_ratio"]),
        "edge_path_ratio_p90": safe_percentile(timeout_parts["edge_path_ratio"], 90),
        "edge_path_ratio_p95": safe_percentile(timeout_parts["edge_path_ratio"], 95),
        "edge_path_ratio_p99": safe_percentile(timeout_parts["edge_path_ratio"], 99),
        "local_ratio_mean": safe_mean(timeout_parts["local_ratio"]),
        "local_ratio_p90": safe_percentile(timeout_parts["local_ratio"], 90),
        "local_ratio_p95": safe_percentile(timeout_parts["local_ratio"], 95),
        "delay_ratio_mean": safe_mean(timeout_parts["delay_ratio"]),
        "delay_ratio_p90": safe_percentile(timeout_parts["delay_ratio"], 90),
        "delay_ratio_p95": safe_percentile(timeout_parts["delay_ratio"], 95),
        "delay_ratio_p99": safe_percentile(timeout_parts["delay_ratio"], 99),
        "deadline_slack_mean": safe_mean(timeout_parts["deadline_slack"]),
        "deadline_slack_p05": safe_percentile(timeout_parts["deadline_slack"], 5),
        "actual_server_load_penalty": 0.0,
    })
    return row, timeout_cost, timeout_parts


def _proposal_train_summary(step_rows: List[Dict[str, float]]) -> Dict[str, float]:
    return {
        "proposal_train_timeout_rate": safe_mean([r.get("timeout_rate", np.nan) for r in step_rows], np.nan),
        "proposal_train_delay": safe_mean([r.get("mean_delay", np.nan) for r in step_rows], np.nan),
        "proposal_train_energy": safe_mean([r.get("mean_vehicle_energy_j", np.nan) for r in step_rows], np.nan),
    }


def run_proposal_training(args, scheme_name: str = "proposal", device=None) -> List[Dict[str, float]]:
    if device is None:
        device = select_device(args.device)
    cfg = build_env_config(args)
    env = CleanUCMECEnv(cfg)
    agent = build_proposal_agent(args, env, device)

    records: List[Dict[str, float]] = []
    for ep in range(int(args.total_episodes)):
        env.cfg.episode = ep
        obs, global_state = env.reset()
        num_costs = 1
        buffer = ConstrainedRolloutBuffer(
            env.num_agents,
            env.obs_dim,
            env.action_dim,
            env.global_obs_dim,
            env.cfg.num_steps_per_episode,
            env.edge_cpu_count,
            num_costs=num_costs,
            device=device,
        )
        rollout_lambda_vec = agent.lambda_vec.copy()
        z_norm = agent.get_constraint_vec()
        constraint_vec_agents = np.repeat(z_norm[None, :], env.num_agents, axis=0).astype(np.float32)
        step_rows: List[Dict[str, float]] = []

        for t in range(env.cfg.num_steps_per_episode):
            mask = env.get_cpu_action_mask()
            if ep == 0 and t == 0:
                cont_mean_all, cpu_logits = agent.get_all_continuous_means_and_cpu_logits(
                    obs,
                    constraint_vecs_np=constraint_vec_agents,
                    cpu_action_mask=mask,
                )
                expected_mean_shape = (env.num_agents, env.edge_cpu_count, env.action_dim)
                expected_logits_shape = (env.num_agents, env.edge_cpu_count)
                if cont_mean_all.shape != expected_mean_shape or cpu_logits.shape != expected_logits_shape:
                    raise RuntimeError(
                        "Proposal actor shape check failed: "
                        f"cont_mean_all={cont_mean_all.shape}, cpu_logits={cpu_logits.shape}"
                    )

            raw, cpu_sample, logp_sample = agent.get_actions(
                obs,
                constraint_vecs_np=constraint_vec_agents,
                deterministic=False,
                cpu_action_mask=mask,
            )
            reward_values, cost_values = agent.get_values(global_state, env.num_agents, constraint_vec_np=z_norm)
            cont = scale_raw_action(raw, env.action_low, env.action_high)
            cpu = np.asarray(cpu_sample, dtype=np.int64)
            logp = np.asarray(logp_sample, dtype=np.float32)
            if not np.array_equal(cpu, np.asarray(cpu_sample, dtype=np.int64)):
                raise RuntimeError("Proposal CPU action was modified before env.step().")

            next_obs, next_global, env_reward, done, info = env.step({"continuous": cont, "edge_cpu": cpu})
            energy = np.asarray(info["energy_j"], dtype=np.float32).reshape(env.num_agents)

            energy_reward = -energy / max(float(args.constrained_energy_ref_j), _EPS)
            timeout_parts = compute_timeout_cost_components(info, args)
            timeout_cost = timeout_parts["timeout_cost"]
            costs = np.zeros((env.num_agents, num_costs), dtype=np.float32)
            costs[:, 0] = timeout_cost

            step_row, _timeout_cost_for_row, timeout_parts = proposal_step_row(info, env_reward, args, env, t)
            step_row.update({
                "train_reward": safe_mean(energy_reward),
                "train_energy_reward": safe_mean(energy_reward),
            })
            step_rows.append(step_row)

            buffer.insert(
                obs,
                global_state,
                raw,
                cpu,
                mask,
                energy_reward,
                costs,
                done,
                reward_values,
                cost_values,
                logp,
                constraint_vecs=constraint_vec_agents,
            )
            obs, global_state = next_obs, next_global
            if bool(np.all(done)):
                break

        last_reward_values, last_cost_values = agent.get_values(global_state, env.num_agents, constraint_vec_np=z_norm)
        buffer.insert_last(obs, global_state, last_reward_values, last_cost_values, constraint_vec=z_norm)
        buffer.compute_gae(float(args.gamma), float(args.gae_lambda))
        train_stats = agent.train(
            buffer,
            mini_batch_size=int(args.mini_batch_size),
            ppo_epochs=int(args.ppo_epochs),
            lambda_vec=rollout_lambda_vec,
        )

        episode_timeout_rate = safe_mean([row.get("timeout_rate", np.nan) for row in step_rows])
        lambda_vec, timeout_gap = agent.update_lambdas(episode_timeout_rate)
        train_stats.update({
            "lambda_timeout": float(lambda_vec[0]),
            "target_timeout_rate": float(agent.target_timeout_rate),
            "constraint_gap_timeout": float(timeout_gap),
        })
        train_stats.update(_proposal_train_summary(step_rows))
        row = make_episode_record(scheme_name, ep + 1, step_rows)
        row.update(train_stats)
        records.append(row)
        print_episode(row, int(args.print_every), int(args.total_episodes))

    if bool(args.save_checkpoints):
        ckpt_dir = os.path.abspath(os.path.join(str(args.output_dir), "checkpoints"))
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {
                "episode": int(args.total_episodes),
                "actor": agent.actor.state_dict(),
                "reward_critic": agent.reward_critic.state_dict(),
                "cost_critic": agent.cost_critic.state_dict(),
                "actor_type": "server_conditioned",
                "lambda_vec": agent.lambda_vec.copy(),
            },
            os.path.join(ckpt_dir, f"{scheme_name}_checkpoint.pt"),
        )
    return records


def configure_runtime(args, project_root: str) -> torch.device:
    os.chdir(project_root)
    if int(args.torch_num_threads) > 0:
        torch.set_num_threads(int(args.torch_num_threads))
    set_global_seed(int(args.seed))
    return select_device(args.device)
