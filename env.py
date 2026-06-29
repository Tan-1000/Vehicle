"""Clean UCMEC proposal environment.

The active path is guarded UAV access, vehicle-side hybrid actions
``[offload_ratio, transmit_power, edge_cpu]``, HD user-centric cell-free uplink
access, PDF-style UL overhead, and convex edge-CPU allocation for the
infrastructure subproblem.  The default fronthaul mode follows the PDF
edge-server abstraction and does not add an explicit AP/UAV-to-edge wireless
fronthaul delay.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .ChannelModels import C_LIGHT_MPS, THERMAL_NOISE_PSD_W_PER_HZ
from .InterferenceModels import compute_hd_cellfree_uplink_rates
from .MobilityModels import MobilitySimulator
from .TaskModels import MMB_TaskGenerator
from .PowerModels import PowerEvaluator
from .cpu_optimizer import optimise_edge_cpu_completion_delay


_EPS = 1e-12


@dataclass
class EnvConfig:
    seed: int = 66
    num_vehicles: int = 30
    num_uavs: int = 15
    num_steps_per_episode: int = 10
    area_length_m: float = 1000.0
    area_width_m: float = 1000.0
    uav_altitude_m: float = 100.0
    uav_grid_cols: int = 5
    n_serving_uavs: int = 3
    max_vehicles_per_uav: int = 10
    total_bandwidth_hz: float = 100e6
    backhaul_bw_hz: float = 100e6
    veh_cpu_freq_max_hz: float = 0.1e9
    tx_power_max_watt: float = 1.0
    vehicle_energy_kappa: float = 2e-27
    vehicle_tx_circuit_power_watt: float = 0.4
    vehicle_local_circuit_power_watt: float = 0.0
    # PDF-style alpha_t.  Default 2.5 corresponds to 40% PA efficiency.
    tx_power_amplifier_coef: float = 2.5
    edge_cpu_freqs_hz: Tuple[float, ...] = (60e9, 60e9, 65e9)
    edge_cpu_positions: Tuple[Tuple[float, float], ...] = ((300.0, 300.0), (600.0, 300.0), (450.0, 600.0))
    edge_cpu_min_alloc_hz: float = 1e7

    # Task model
    task_size_min_bits: float = 300.0 * 1024.0 * 8.0
    task_size_max_bits: float = 600.0 * 1024.0 * 8.0
    cycles_per_bit_min: float = 300.0
    cycles_per_bit_max: float = 600.0
    deadline_min_s: float = 0.15
    deadline_max_s: float = 0.35

    # Guarded end-to-end association weights.
    candidate_pool_size: int = 10
    access_guard_eta: float = 0.95
    access_delay_guard: float = 1.05
    w_access: float = 1.0
    w_fronthaul: float = 0.2
    w_load: float = 0.2

    # Reward.
    reward_energy_weight: float = 1.0
    reward_delay_weight: float = 1.0
    delay_under_weight: float = 0.05
    delay_over_weight: float = 5.0
    energy_ref_j: float = 1.0
    delay_cost_cap: float = 200.0

    # Channel defaults.
    carrier_freq_hz: float = 5.9e9
    access_tx_gain_dbi: float = 5.0
    access_rx_gain_dbi: float = 2.0
    access_shadowing_std_db: float = 3.0
    uav_antennas: int = 4
    access_receiver: str = "mmse"
    access_mode: str = "hd_cellfree_uplink"
    hd_ul_fraction: float = 1.0
    channel_small_fading: bool = True
    rician_k_factor: float = 3.0
    # PDF-style v_u: UL protocol/control overhead.  Default 0.1 is a
    # configurable fallback when a scenario does not specify v_u explicitly.
    ul_overhead_ratio: float = 0.1
    fronthaul_mode: str = "pdf_ideal"
    access_association_mode: str = "guarded"
    offload_active_threshold: float = 0.02
    min_offload_bits: float = 2e5
    tx_power_active_threshold: float = 1e-4
    backhaul_carrier_freq_hz: float = 5.8e9
    backhaul_tx_power_dbm: float = 27.0
    backhaul_tx_gain_dbi: float = 15.0
    backhaul_rx_gain_dbi: float = 15.0
    backhaul_noise_figure_db: float = 3.0

    # Mobility.
    highway_mode: bool = False
    mobility_dt_s: float = 0.1


class CleanUCMECEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        if self.cfg.fronthaul_mode not in {"pdf_ideal", "wireless_extended"}:
            raise ValueError("fronthaul_mode must be 'pdf_ideal' or 'wireless_extended'.")
        if self.cfg.access_association_mode not in {"guarded", "nearest_single", "nearest_k"}:
            raise ValueError(
                "access_association_mode must be 'guarded', 'nearest_single', or 'nearest_k'."
            )
        if float(self.cfg.ul_overhead_ratio) < 0.0:
            raise ValueError("ul_overhead_ratio must be non-negative.")
        self.rng = np.random.default_rng(cfg.seed)
        self.num_agents = int(cfg.num_vehicles)
        self.n_serving_uavs = int(cfg.n_serving_uavs)
        self.edge_cpu_freqs_hz = np.asarray(cfg.edge_cpu_freqs_hz, dtype=float)
        self.edge_cpu_count = int(self.edge_cpu_freqs_hz.size)
        self.edge_cpu_positions_xyz = self._parse_edge_positions()
        self.uav_positions_xyz = self._build_uav_positions()
        self.uav_edge_rates_bps = self._compute_uav_edge_rates()
        self.power_evaluator = PowerEvaluator(
            kappa_v=cfg.vehicle_energy_kappa,
            kappa_u=0.0,
            tx_circuit_power_watt=cfg.vehicle_tx_circuit_power_watt,
            local_circuit_power_watt=cfg.vehicle_local_circuit_power_watt,
            tx_power_amplifier_coef=cfg.tx_power_amplifier_coef,
        )

        # Vehicle actor: continuous [offload_ratio, tx_power] + discrete edge CPU.
        self.action_dim = 2
        self.action_low = np.array([0.0, 0.0], dtype=np.float32)
        self.action_high = np.array([1.0, cfg.tx_power_max_watt], dtype=np.float32)
        self.base_obs_dim = 22
        self.cpu_context_dim = 10
        self.obs_dim = self.base_obs_dim + self.edge_cpu_count * self.cpu_context_dim
        self.global_obs_dim = self.obs_dim * self.num_agents

        self.current_step = 0
        self.mobility = None
        self.task_generators = None
        self.current_tasks = None
        self.prev_actions = np.zeros((self.num_agents, 3), dtype=np.float32)
        self.prev_cpu_selection = np.zeros(self.num_agents, dtype=np.int64)
        self.prev_edge_utilization = np.zeros(self.edge_cpu_count, dtype=float)
        self.prev_access_rate_bps = np.zeros(self.num_agents, dtype=float)
        self.prev_access_sinr = np.zeros(self.num_agents, dtype=float)
        self.prev_access_se = np.zeros(self.num_agents, dtype=float)
        self.vehicle_positions_xyz = None
        self.channel_gains = None
        self.path_loss_db = None
        self.distance_m = None
        self.access_channels = None
        self.serving_matrix = None
        self.vehicle_uav_indices = None

    # ------------------------------------------------------------------
    # Reset and state construction.
    # ------------------------------------------------------------------

    def reset(self):
        self.current_step = 0
        self.rng = np.random.default_rng(self.cfg.seed + int(getattr(self.cfg, "episode", 0)) * 9973)
        self.mobility = MobilitySimulator(
            area_length_m=self.cfg.area_length_m,
            area_width_m=self.cfg.area_width_m,
            num_vehicles=self.num_agents,
            uav_positions={f"uav_{i}": p for i, p in enumerate(self.uav_positions_xyz)},
            highway_mode=self.cfg.highway_mode,
            rng_seed=int(self.rng.integers(0, 2**31 - 1)),
        )
        self.task_generators = [self._make_task_generator(i) for i in range(self.num_agents)]
        self.current_tasks = [self._new_task(i) for i in range(self.num_agents)]
        self.prev_actions[:] = 0.0
        self.prev_cpu_selection[:] = 0
        self.prev_edge_utilization[:] = 0.0
        self.prev_access_rate_bps[:] = 0.0
        self.prev_access_sinr[:] = 0.0
        self.prev_access_se[:] = 0.0
        self.vehicle_positions_xyz = self._vehicle_position_matrix()
        self._refresh_channel_and_association()
        return self._get_obs(), self._get_global_state()

    def _make_task_generator(self, idx: int) -> MMB_TaskGenerator:
        return MMB_TaskGenerator(
            transition_matrix=np.array([[0.92, 0.08], [0.15, 0.85]], dtype=float),
            arrival_probs=np.array([1.0, 1.0], dtype=float),
            initial_state=int(self.rng.integers(0, 2)),
            size_distribution="uniform",
            size_min_bits=self.cfg.task_size_min_bits,
            size_max_bits=self.cfg.task_size_max_bits,
            cycles_per_bit_distribution="uniform",
            cycles_per_bit_min=self.cfg.cycles_per_bit_min,
            cycles_per_bit_max=self.cfg.cycles_per_bit_max,
            deadline_distribution="uniform",
            deadline_min_s=self.cfg.deadline_min_s,
            deadline_max_s=self.cfg.deadline_max_s,
            rng_seed=int(self.rng.integers(0, 2**31 - 1)),
        )

    def _new_task(self, idx: int) -> Dict[str, float]:
        task = self.task_generators[idx].generate_task_step()
        # arrival_probs are one, but keep a defensive fallback.
        while task is None:
            task = self.task_generators[idx].generate_task_step()
        return task

    def _vehicle_position_matrix(self):
        pos_dict = self.mobility.get_vehicle_positions()
        arr = np.zeros((self.num_agents, 3), dtype=float)
        for i in range(self.num_agents):
            arr[i] = np.asarray(pos_dict[f"vehicle_{i}"], dtype=float)
        return arr

    # ------------------------------------------------------------------
    # Geometry and channel models.
    # ------------------------------------------------------------------

    def _parse_edge_positions(self):
        out = np.zeros((self.edge_cpu_count, 3), dtype=float)
        positions = list(self.cfg.edge_cpu_positions)
        for k in range(self.edge_cpu_count):
            if k < len(positions):
                out[k, 0] = float(positions[k][0])
                out[k, 1] = float(positions[k][1])
            else:
                out[k, 0] = (k + 1) * self.cfg.area_length_m / (self.edge_cpu_count + 1)
                out[k, 1] = 0.5 * self.cfg.area_width_m
        return out

    def _build_uav_positions(self):
        U = int(self.cfg.num_uavs)
        cols = max(1, int(self.cfg.uav_grid_cols))
        rows = int(math.ceil(U / cols))
        xs = np.linspace(0.15 * self.cfg.area_length_m, 0.85 * self.cfg.area_length_m, cols)
        ys = np.linspace(0.15 * self.cfg.area_width_m, 0.85 * self.cfg.area_width_m, rows)
        pts = []
        for y in ys:
            for x in xs:
                pts.append([x, y, self.cfg.uav_altitude_m])
                if len(pts) == U:
                    return np.asarray(pts, dtype=float)
        return np.asarray(pts, dtype=float)

    @staticmethod
    def _db_to_linear(x_db):
        return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)

    @staticmethod
    def _dbm_to_watt(x_dbm):
        return 1e-3 * 10.0 ** (float(x_dbm) / 10.0)

    def _compute_access_channels(self):
        veh = self.vehicle_positions_xyz[:, None, :]
        uav = self.uav_positions_xyz[None, :, :]
        d = np.linalg.norm(veh - uav, axis=2)
        d = np.maximum(d, 1e-9)
        wavelength = C_LIGHT_MPS / float(self.cfg.carrier_freq_hz)
        fspl_db = 20.0 * np.log10(4.0 * np.pi * d / wavelength)
        shadow = self.rng.normal(0.0, self.cfg.access_shadowing_std_db, size=d.shape)
        path_loss_db = fspl_db + shadow
        gain = (
            self._db_to_linear(self.cfg.access_tx_gain_dbi)
            * self._db_to_linear(self.cfg.access_rx_gain_dbi)
            * self._db_to_linear(-path_loss_db)
        )
        V, U = gain.shape
        M = max(1, int(self.cfg.uav_antennas))
        beta_sqrt = np.sqrt(np.maximum(gain, 0.0))[:, :, None]
        if bool(self.cfg.channel_small_fading):
            k_factor = max(float(self.cfg.rician_k_factor), 0.0)
            los_weight = math.sqrt(k_factor / (k_factor + 1.0)) if k_factor > 0.0 else 0.0
            nlos_weight = math.sqrt(1.0 / (k_factor + 1.0))
            phase = np.exp(-1j * 2.0 * np.pi * d / wavelength)[:, :, None]
            h_los = phase * np.ones((V, U, M), dtype=np.complex128)
            h_nlos = (
                self.rng.standard_normal((V, U, M))
                + 1j * self.rng.standard_normal((V, U, M))
            ) / math.sqrt(2.0)
            access_channels = beta_sqrt * (los_weight * h_los + nlos_weight * h_nlos)
        else:
            access_channels = beta_sqrt * np.ones((V, U, M), dtype=np.complex128)
        return (
            gain.astype(float),
            path_loss_db.astype(float),
            d.astype(float),
            access_channels.astype(np.complex128),
        )

    def _compute_uav_edge_rates(self):
        uav = self.uav_positions_xyz[:, None, :]
        edge = self.edge_cpu_positions_xyz[None, :, :]
        d = np.maximum(np.linalg.norm(uav - edge, axis=2), 1e-9)
        wavelength = C_LIGHT_MPS / float(self.cfg.backhaul_carrier_freq_hz)
        fspl_db = 20.0 * np.log10(4.0 * np.pi * d / wavelength)
        rx_dbm = self.cfg.backhaul_tx_power_dbm + self.cfg.backhaul_tx_gain_dbi + self.cfg.backhaul_rx_gain_dbi - fspl_db
        noise_dbm = -173.975 + 10.0 * np.log10(self.cfg.backhaul_bw_hz) + self.cfg.backhaul_noise_figure_db
        snr = self._db_to_linear(rx_dbm - noise_dbm)
        return np.maximum(self.cfg.backhaul_bw_hz * np.log2(1.0 + snr), 1e-12)

    def _refresh_channel_and_association(self):
        (
            self.channel_gains,
            self.path_loss_db,
            self.distance_m,
            self.access_channels,
        ) = self._compute_access_channels()
        self.vehicle_uav_indices, self.serving_matrix = self._guarded_e2e_association()

    def _guarded_e2e_association(self):
        V, U = self.channel_gains.shape
        L = min(self.n_serving_uavs, U)
        if self.cfg.access_association_mode == "nearest_single":
            assignments = np.zeros((V, 1), dtype=int)
            serving = np.zeros((V, U), dtype=bool)
            nearest = np.argmin(self.distance_m, axis=1)
            assignments[:, 0] = nearest.astype(int)
            serving[np.arange(V), nearest] = True
            return assignments, serving

        if self.cfg.access_association_mode == "nearest_k":
            L = min(int(self.cfg.n_serving_uavs), U)
            assignments = np.zeros((V, L), dtype=int)
            serving = np.zeros((V, U), dtype=bool)
            nearest_k = np.argsort(self.distance_m, axis=1)[:, :L]
            assignments[:, :] = nearest_k.astype(int)
            for i in range(V):
                serving[i, nearest_k[i]] = True
            return assignments, serving

        pool = max(L, min(int(self.cfg.candidate_pool_size), U))
        assignments = np.zeros((V, L), dtype=int)
        serving = np.zeros((V, U), dtype=bool)
        uav_loads = np.zeros(U, dtype=int)

        # Strongest access links first so capacity guards protect high-quality links.
        vehicle_order = np.argsort(-np.max(self.channel_gains, axis=1))
        for i in vehicle_order:
            ranked = np.argsort(-self.channel_gains[i])[:pool]
            ref = tuple(np.argsort(-self.channel_gains[i])[:L])
            ref_gain = float(np.sum(self.channel_gains[i, list(ref)]))
            ref_dist = float(np.mean(self.distance_m[i, list(ref)]))
            ref_access_delay_proxy = 1.0 / max(ref_gain, _EPS)
            if self.cfg.fronthaul_mode == "pdf_ideal":
                ref_front = 1.0
            else:
                ref_front = float(np.mean(np.max(self.uav_edge_rates_bps[list(ref), :], axis=1)))

            best_set = ref
            best_score = np.inf
            for cand in itertools.combinations(ranked.tolist(), L):
                cand = tuple(cand)
                gain = float(np.sum(self.channel_gains[i, list(cand)]))
                access_delay_proxy = 1.0 / max(gain, _EPS)
                if gain < self.cfg.access_guard_eta * ref_gain:
                    continue
                if access_delay_proxy > self.cfg.access_delay_guard * ref_access_delay_proxy:
                    continue

                # Soft load guard. Over-capacity candidates are not forbidden, but
                # receive a large penalty so the association stays robust.
                overload = np.maximum((uav_loads[list(cand)] + 1) - self.cfg.max_vehicles_per_uav, 0)
                load_penalty = float(np.mean((uav_loads[list(cand)] + 1) / max(self.cfg.max_vehicles_per_uav, 1)))
                load_penalty += 10.0 * float(np.sum(overload))

                if self.cfg.fronthaul_mode == "pdf_ideal":
                    front_ratio = 1.0
                else:
                    front = float(np.mean(np.max(self.uav_edge_rates_bps[list(cand), :], axis=1)))
                    front_ratio = ref_front / max(front, _EPS)
                dist_ratio = float(np.mean(self.distance_m[i, list(cand)])) / max(ref_dist, _EPS)
                access_ratio = ref_gain / max(gain, _EPS)
                score = (
                    self.cfg.w_access * access_ratio
                    + self.cfg.w_fronthaul * front_ratio
                    + self.cfg.w_load * load_penalty
                    + 0.05 * dist_ratio
                )
                if score < best_score:
                    best_score = score
                    best_set = cand

            assignments[i, :] = np.asarray(best_set, dtype=int)
            serving[i, list(best_set)] = True
            uav_loads[list(best_set)] += 1
        return assignments, serving

    # ------------------------------------------------------------------
    # Observation and action mask.
    # ------------------------------------------------------------------

    def _effective_front_rates_all_cpus(self):
        V = self.num_agents
        K = self.edge_cpu_count
        rates = np.zeros((V, K), dtype=float)
        uav_loads = np.maximum(np.sum(self.serving_matrix, axis=0).astype(float), 1.0)
        for i in range(V):
            uavs = np.where(self.serving_matrix[i])[0]
            if uavs.size == 0:
                continue
            for k in range(K):
                rates[i, k] = float(np.sum(self.uav_edge_rates_bps[uavs, k] / uav_loads[uavs]))
        return np.maximum(rates, 1e-12)

    def get_cpu_action_mask(self):
        if self.cfg.fronthaul_mode == "pdf_ideal":
            return np.ones((self.num_agents, self.edge_cpu_count), dtype=np.float32)
        rates = self._effective_front_rates_all_cpus()
        mask = rates > 1e5
        empty = ~np.any(mask, axis=1)
        mask[empty, :] = True
        return mask.astype(np.float32)

    def _estimate_ul_rate_proxy_at_pmax(self):
        """Current-channel UL full-offload proxy for deadline-aware observations."""
        if self.access_channels is None or self.serving_matrix is None:
            return np.ones(self.num_agents, dtype=float)
        rates = compute_hd_cellfree_uplink_rates(
            access_channels=self.access_channels,
            serving_matrix=self.serving_matrix,
            tx_powers_watt=np.full(self.num_agents, float(self.cfg.tx_power_max_watt), dtype=float),
            active_mask=np.ones(self.num_agents, dtype=bool),
            bandwidth_hz=self.cfg.total_bandwidth_hz,
            noise_psd_w_per_hz=THERMAL_NOISE_PSD_W_PER_HZ,
            receiver=self.cfg.access_receiver,
            hd_ul_fraction=self.cfg.hd_ul_fraction,
        )["rates_bps"]
        return np.maximum(rates, _EPS)

    def _get_obs(self):
        V, K = self.num_agents, self.edge_cpu_count
        obs = np.zeros((V, self.obs_dim), dtype=np.float32)
        if self.cfg.fronthaul_mode == "pdf_ideal":
            front_rates = np.full((V, K), float(self.cfg.backhaul_bw_hz), dtype=float)
        elif self.cfg.fronthaul_mode == "wireless_extended":
            front_rates = self._effective_front_rates_all_cpus()
        else:
            raise ValueError(f"Unsupported fronthaul_mode: {self.cfg.fronthaul_mode}")
        max_edge_freq = max(float(np.max(self.edge_cpu_freqs_hz)), _EPS)
        step_remaining = 1.0 - self.current_step / max(self.cfg.num_steps_per_episode, 1)
        ul_rate_proxy = self._estimate_ul_rate_proxy_at_pmax()

        for i in range(V):
            task = self.current_tasks[i]
            selected = self.vehicle_uav_indices[i]
            deadline = max(float(task["deadline"]), _EPS)
            local_full_delay = float(task["cycles"]) / max(self.cfg.veh_cpu_freq_max_hz, _EPS)
            local_full_delay_ratio = local_full_delay / deadline
            min_offload_for_local_deadline = max(0.0, 1.0 - deadline / max(local_full_delay, _EPS))
            ul_full_delay_proxy = (
                (1.0 + float(self.cfg.ul_overhead_ratio))
                * float(task["size_bits"])
                / max(float(ul_rate_proxy[i]), _EPS)
            )
            ul_full_delay_proxy_ratio = ul_full_delay_proxy / deadline
            access_rate_proxy_norm = float(np.clip(np.log10(float(ul_rate_proxy[i]) + 1.0) / 10.0, 0.0, 1.5))
            base = []
            base.extend([
                self.vehicle_positions_xyz[i, 0] / self.cfg.area_length_m,
                self.vehicle_positions_xyz[i, 1] / self.cfg.area_width_m,
            ])
            base.extend(self.prev_actions[i].tolist())
            base.extend([
                task["size_bits"] / max(self.cfg.task_size_max_bits, _EPS),
                task["cycles"] / max(self.cfg.task_size_max_bits * self.cfg.cycles_per_bit_max, _EPS),
                task["deadline"] / max(self.cfg.deadline_max_s, _EPS),
            ])
            for u in selected[:3]:
                base.append(float(np.clip(self.path_loss_db[i, u] / 160.0, 0.0, 2.0)))
            while len(base) < 11:
                base.append(1.0)
            for u in selected[:3]:
                base.append(float(np.clip(self.distance_m[i, u] / 1500.0, 0.0, 2.0)))
            while len(base) < 14:
                base.append(1.0)
            base.append(step_remaining)
            base.extend([
                float(np.clip(np.log10(self.prev_access_rate_bps[i] + 1.0) / 10.0, 0.0, 1.5)),
                float(np.clip((np.log10(self.prev_access_sinr[i] + 1e-12) + 12.0) / 12.0, 0.0, 2.0)),
                float(np.clip(self.prev_access_se[i] / 10.0, 0.0, 2.0)),
                float(np.clip(local_full_delay_ratio, 0.0, 5.0) / 5.0),
                float(np.clip(ul_full_delay_proxy_ratio, 0.0, 5.0) / 5.0),
                float(np.clip(min_offload_for_local_deadline, 0.0, 1.0)),
                access_rate_proxy_norm,
            ])
            obs[i, :self.base_obs_dim] = np.asarray(base[:self.base_obs_dim], dtype=np.float32)

            offset = self.base_obs_dim
            for k in range(K):
                nominal_load = 1.0 + float(np.sum(self.prev_cpu_selection == k))
                nominal_cpu = max(self.edge_cpu_freqs_hz[k] / nominal_load, 1e6)
                if self.cfg.fronthaul_mode == "pdf_ideal":
                    front_delay = 0.0
                else:
                    front_delay = task["size_bits"] / max(front_rates[i, k], _EPS)
                comp_delay = task["cycles"] / nominal_cpu
                edge_full_compute_delay = float(task["cycles"]) / max(float(self.edge_cpu_freqs_hz[k]), _EPS)
                edge_full_compute_delay_ratio = edge_full_compute_delay / deadline
                edge_full_path_delay_proxy_ratio = ul_full_delay_proxy_ratio + edge_full_compute_delay_ratio
                predicted_total_delay_proxy_ratio = max(local_full_delay_ratio, edge_full_path_delay_proxy_ratio)
                server_residual_capacity_proxy = float(np.clip(1.0 - self.prev_edge_utilization[k], 0.0, 1.0))
                obs[i, offset:offset + self.cpu_context_dim] = np.asarray([
                    np.clip(np.log10(front_rates[i, k] + 1.0) / 10.0, 0.0, 1.5),
                    self.edge_cpu_freqs_hz[k] / max_edge_freq,
                    self.prev_edge_utilization[k],
                    np.clip(front_delay / deadline, 0.0, 5.0) / 5.0,
                    np.clip(comp_delay / deadline, 0.0, 5.0) / 5.0,
                    1.0 if self.prev_cpu_selection[i] == k else 0.0,
                    np.clip(edge_full_compute_delay_ratio, 0.0, 5.0) / 5.0,
                    np.clip(edge_full_path_delay_proxy_ratio, 0.0, 5.0) / 5.0,
                    server_residual_capacity_proxy,
                    np.clip(predicted_total_delay_proxy_ratio, 0.0, 5.0) / 5.0,
                ], dtype=np.float32)
                offset += self.cpu_context_dim
        return obs

    def _get_global_state(self):
        return self._get_obs().reshape(-1).astype(np.float32)

    # ------------------------------------------------------------------
    # Environment step.
    # ------------------------------------------------------------------

    def step(self, action_dict):
        cont = np.asarray(action_dict["continuous"], dtype=float)
        edge_cpu = np.asarray(action_dict["edge_cpu"], dtype=int).reshape(self.num_agents)
        raw_offload = np.clip(cont[:, 0], 0.0, 1.0)
        raw_tx_power = np.clip(cont[:, 1], 0.0, self.cfg.tx_power_max_watt)
        edge_cpu = np.clip(edge_cpu, 0, self.edge_cpu_count - 1)

        size = np.array([t["size_bits"] for t in self.current_tasks], dtype=float)
        cycles = np.array([t["cycles"] for t in self.current_tasks], dtype=float)
        deadlines = np.array([t["deadline"] for t in self.current_tasks], dtype=float)

        raw_offloaded_bits = raw_offload * size
        active = (
            (raw_offload >= self.cfg.offload_active_threshold)
            & (raw_offloaded_bits >= self.cfg.min_offload_bits)
            & (raw_tx_power >= self.cfg.tx_power_active_threshold)
        )
        offload = np.where(active, raw_offload, 0.0)
        tx_power = np.where(active, raw_tx_power, 0.0)
        tx_active = tx_power

        rate_res = compute_hd_cellfree_uplink_rates(
            access_channels=self.access_channels,
            serving_matrix=self.serving_matrix,
            tx_powers_watt=tx_active,
            active_mask=active,
            bandwidth_hz=self.cfg.total_bandwidth_hz,
            noise_psd_w_per_hz=THERMAL_NOISE_PSD_W_PER_HZ,
            receiver=self.cfg.access_receiver,
            hd_ul_fraction=self.cfg.hd_ul_fraction,
        )
        access_rates = np.maximum(rate_res["rates_bps"], 1e-12)
        if self.cfg.fronthaul_mode == "pdf_ideal":
            selected_front_rates = np.full(self.num_agents, -1.0, dtype=float)
        elif self.cfg.fronthaul_mode == "wireless_extended":
            front_rates_all = self._effective_front_rates_all_cpus()
            selected_front_rates = front_rates_all[np.arange(self.num_agents), edge_cpu]
        else:
            raise ValueError(f"Unsupported fronthaul_mode: {self.cfg.fronthaul_mode}")

        local_cycles = (1.0 - offload) * cycles
        offloaded_bits = offload * size
        offloaded_cycles = offload * cycles

        T_local = local_cycles / max(self.cfg.veh_cpu_freq_max_hz, _EPS)
        T_ul_payload = np.zeros(self.num_agents, dtype=float)
        T_trans = np.zeros(self.num_agents, dtype=float)
        T_ul_overhead_delay = np.zeros(self.num_agents, dtype=float)
        T_front = np.zeros(self.num_agents, dtype=float)
        T_ul_payload[active] = offloaded_bits[active] / np.maximum(access_rates[active], _EPS)
        T_trans[active] = (1.0 + float(self.cfg.ul_overhead_ratio)) * T_ul_payload[active]
        T_ul_overhead_delay[active] = T_trans[active] - T_ul_payload[active]
        if self.cfg.fronthaul_mode == "wireless_extended":
            T_front[active] = offloaded_bits[active] / np.maximum(selected_front_rates[active], _EPS)
        T_radio = T_trans + T_front

        alloc_override = action_dict.get("edge_cpu_alloc_hz_override", None)
        if alloc_override is None:
            cpu_result = optimise_edge_cpu_completion_delay(
                edge_cpu_freqs_hz=self.edge_cpu_freqs_hz,
                edge_cpu_assignments=edge_cpu,
                local_delays_s=T_local,
                radio_delays_s=T_radio,
                offloaded_cycles=offloaded_cycles,
                active_mask=active,
                min_alloc_hz=self.cfg.edge_cpu_min_alloc_hz,
            )
        else:
            alloc_hz_override = np.asarray(alloc_override, dtype=float)
            if alloc_hz_override.shape != (self.num_agents,):
                raise ValueError(
                    "edge_cpu_alloc_hz_override must have shape "
                    f"({self.num_agents},), got {alloc_hz_override.shape}"
                )
            alloc_hz_override = np.where(active, np.maximum(alloc_hz_override, 0.0), 0.0)
            alloc_hz = np.zeros(self.num_agents, dtype=float)
            loads = np.zeros(self.edge_cpu_count, dtype=int)
            util = np.zeros(self.edge_cpu_count, dtype=float)
            for k in range(self.edge_cpu_count):
                idx = np.where((edge_cpu == k) & active & (offloaded_cycles > _EPS))[0]
                loads[k] = int(idx.size)
                if idx.size == 0:
                    continue
                requested = alloc_hz_override[idx]
                total_requested = float(np.sum(requested))
                capacity = float(max(self.edge_cpu_freqs_hz[k], 0.0))
                if total_requested > capacity > _EPS:
                    requested = requested * (capacity / total_requested)
                    total_requested = capacity
                alloc_hz[idx] = requested
                util[k] = total_requested / max(capacity, _EPS) if capacity > _EPS else 0.0
            edge_compute_delay_s = np.zeros(self.num_agents, dtype=float)
            has_alloc = alloc_hz > _EPS
            edge_compute_delay_s[has_alloc] = offloaded_cycles[has_alloc] / alloc_hz[has_alloc]
            edge_compute_delay_s[active & ~has_alloc] = np.inf
            cpu_result = {
                "edge_cpu_alloc_hz": alloc_hz,
                "T_edge_compute_s": edge_compute_delay_s,
                "T_total_optimised_s": np.maximum(T_local, T_radio + edge_compute_delay_s),
                "edge_cpu_loads": loads,
                "edge_cpu_utilization": np.clip(util, 0.0, 1.0),
                "active_offload_count": int(np.sum(active)),
            }
        alloc_hz = cpu_result["edge_cpu_alloc_hz"]
        T_edge = cpu_result["T_edge_compute_s"]
        T_edge[~active] = 0.0
        alloc_frac = np.zeros(self.num_agents, dtype=float)
        for k in range(self.edge_cpu_count):
            idx = edge_cpu == k
            capacity = float(max(self.edge_cpu_freqs_hz[k], _EPS))
            alloc_frac[idx] = alloc_hz[idx] / capacity
        alloc_starved = active & (alloc_hz <= _EPS)
        T_edge_path = T_radio + T_edge
        T_total = np.maximum(T_local, T_edge_path)

        # Vehicle-side energy follows the UL part of the PDF model:
        # E_ul = (P_tx_circuit + alpha_t * P_tx) * T_ul.  Here T_trans is
        # already multiplied by (1 + ul_overhead_ratio).  No DL receiver energy
        # or AP/UAV fronthaul energy is included in this half-duplex project.
        energy_terms = self.power_evaluator.compute_vehicle_energy_vectorized(
            offload_ratio=offload,
            veh_cpu_freq=self.cfg.veh_cpu_freq_max_hz,
            tx_power=tx_power,
            T_local=T_local,
            T_trans=T_trans,
            local_active=offload < 1.0 - _EPS,
            tx_active=active,
        )
        E_local_dynamic = energy_terms["E_local_dynamic"]
        E_local_circuit = energy_terms["E_local_circuit"]
        E_local = energy_terms["E_local"]
        E_tx_radiated = energy_terms["E_tx_radiated"]
        E_tx_circuit = energy_terms["E_tx_circuit"]
        E_tx = energy_terms["E_tx"]
        E_circuit = energy_terms["E_circuit"]
        energy = energy_terms["E_vehicle"]

        ratio = T_total / np.maximum(deadlines, _EPS)
        delay_cost = self.cfg.delay_under_weight * np.minimum(ratio, 1.0)
        delay_cost += self.cfg.delay_over_weight * np.maximum(ratio - 1.0, 0.0)
        delay_cost = np.minimum(delay_cost, self.cfg.delay_cost_cap)
        energy_cost = energy / max(self.cfg.energy_ref_j, _EPS)
        rewards = -(self.cfg.reward_energy_weight * energy_cost + self.cfg.reward_delay_weight * delay_cost)

        timeout = T_total > deadlines
        info = {
            "T_total": T_total,
            "T_local": T_local,
            "T_ul_payload": T_ul_payload,
            "T_trans": T_trans,
            "T_ul_overhead_delay": T_ul_overhead_delay,
            "T_fronthaul": T_front,
            "T_edge_compute": T_edge,
            "T_edge_path": T_edge_path,
            "deadline": deadlines,
            "deadline_s": deadlines,
            "task_size_bits": size,
            "cycles": cycles,
            "timeout_mask": timeout,
            "energy_j": energy,
            "E_local_j": E_local,
            "E_tx_j": E_tx,
            "E_local_dynamic_j": E_local_dynamic,
            "E_local_circuit_j": E_local_circuit,
            "E_tx_radiated_j": E_tx_radiated,
            "E_tx_circuit_j": E_tx_circuit,
            "E_circuit_j": E_circuit,
            "offload_ratio": offload,
            "raw_offload_ratio": raw_offload,
            "active_mask": active,
            "active_offload_mask": active,
            "tx_power_w": tx_power,
            "edge_cpu": edge_cpu,
            "edge_cpu_alloc_hz": alloc_hz,
            "edge_cpu_alloc_frac": alloc_frac,
            "edge_cpu_alloc_starved_mask": alloc_starved,
            "edge_cpu_loads": cpu_result["edge_cpu_loads"],
            "edge_cpu_utilization": cpu_result["edge_cpu_utilization"],
            "access_rate_bps": access_rates,
            "access_sinr": rate_res["sinr"],
            "access_spectral_efficiency_bpshz": rate_res["spectral_efficiency_bpshz"],
            "access_effective_bandwidth_hz": rate_res["effective_bandwidth_hz"],
            "access_useful_power_watt": rate_res["useful_power_watt"],
            "access_interference_power_watt": rate_res["interference_power_watt"],
            "access_noise_power_watt": rate_res["noise_power_watt"],
            "access_serving_antennas": rate_res["serving_antennas"],
            "access_receiver": rate_res["receiver_type"],
            "selected_front_rate_bps": selected_front_rates,
            "fronthaul_mode": self.cfg.fronthaul_mode,
            "ul_overhead_ratio": float(self.cfg.ul_overhead_ratio),
            "tx_power_amplifier_coef": float(self.cfg.tx_power_amplifier_coef),
            "delay_cost": delay_cost,
            "energy_cost": energy_cost,
            "serving_uav_count": np.sum(self.serving_matrix, axis=1),
            "uav_loads": np.sum(self.serving_matrix, axis=0),
        }

        self.prev_access_rate_bps = rate_res["rates_bps"].copy()
        self.prev_access_sinr = rate_res["sinr"].copy()
        self.prev_access_se = rate_res["spectral_efficiency_bpshz"].copy()

        self.prev_actions[:, 0] = offload.astype(np.float32)
        self.prev_actions[:, 1] = (tx_power / max(self.cfg.tx_power_max_watt, _EPS)).astype(np.float32)
        self.prev_actions[:, 2] = (edge_cpu / max(self.edge_cpu_count - 1, 1)).astype(np.float32)
        self.prev_cpu_selection = edge_cpu.copy()
        self.prev_edge_utilization = cpu_result["edge_cpu_utilization"].copy()

        self.current_step += 1
        done_flag = self.current_step >= self.cfg.num_steps_per_episode
        dones = np.full(self.num_agents, done_flag, dtype=bool)

        if not done_flag:
            self.mobility.update_vehicle_states(self.cfg.mobility_dt_s)
            self.vehicle_positions_xyz = self._vehicle_position_matrix()
            self.current_tasks = [self._new_task(i) for i in range(self.num_agents)]
            self._refresh_channel_and_association()

        next_obs = self._get_obs()
        next_global = next_obs.reshape(-1).astype(np.float32)
        return next_obs, next_global, rewards.astype(np.float32), dones, info
