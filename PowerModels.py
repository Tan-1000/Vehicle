import numpy as np


class PowerEvaluator:
    """
    Vehicle-side power/energy evaluator for UCMEC.

    This version keeps only MD/vehicle-side energy.  Its uplink term follows
    the PDF-side model E_ul = (P_tx_circuit + alpha_t * P_tx) * T_ul.
    `P_tx_circuit` corresponds to the RF/baseband circuit active power P_t, and
    `tx_power_amplifier_coef` corresponds to alpha_t.  Server/cloud energy,
    DL receiver energy, and AP/UAV fronthaul energy are intentionally excluded.

    Vehicle task energy terms:
        E_local_dynamic = kappa_v * f_v^3 * T_local, if local part exists
        E_local_circuit = P_local_circuit * T_local, if enabled and local part exists
        E_tx_radiated   = alpha_tx * P_tx * T_ul, if offloaded part exists
        E_tx_circuit    = P_tx_circuit * T_ul, if offloaded part exists
        E_vehicle       = E_local_dynamic + E_local_circuit
                        + E_tx_radiated + E_tx_circuit

    `T_trans` passed by the environment is the effective UL transmission delay
    after multiplying payload delay by (1 + v_u).  By default,
    P_local_circuit=0, P_tx_circuit=0.4 W, and alpha_tx=2.5, which corresponds
    to a configurable 40% PA-efficiency fallback rather than a claimed PDF
    table value.
    """

    def __init__(
        self,
        kappa_v,
        kappa_u=0.0,
        tx_circuit_power_watt=0.4,
        local_circuit_power_watt=0.0,
        tx_power_amplifier_coef=2.5,
    ):
        self.kappa_v = float(kappa_v)
        self.kappa_u = float(kappa_u)
        self.tx_circuit_power_watt = float(tx_circuit_power_watt)
        self.local_circuit_power_watt = float(local_circuit_power_watt)
        self.tx_power_amplifier_coef = float(tx_power_amplifier_coef)

        if self.kappa_v < 0.0 or self.kappa_u < 0.0:
            raise ValueError("kappa_v and kappa_u must be non-negative.")
        if self.tx_circuit_power_watt < 0.0 or self.local_circuit_power_watt < 0.0:
            raise ValueError("Circuit powers must be non-negative.")
        if self.tx_power_amplifier_coef < 1.0:
            raise ValueError("tx_power_amplifier_coef should be >= 1.0 for a physical PA model.")

    @staticmethod
    def _to_nonnegative_scalar(value, name):
        scalar = float(value)
        if scalar < 0.0:
            raise ValueError(f"{name} must be non-negative.")
        return scalar

    @staticmethod
    def _to_frequency_array(values, name):
        array = np.asarray(values, dtype=float).reshape(-1)
        if np.any(array < 0.0):
            raise ValueError(f"{name} cannot contain negative frequencies.")
        return array

    @staticmethod
    def _to_array(values, name):
        array = np.asarray(values, dtype=float)
        if np.any(array < 0.0):
            raise ValueError(f"{name} cannot contain negative values.")
        return array

    def compute_vehicle_dynamic_power(self, offload_ratio, veh_cpu_freq, tx_power):
        """Compute instantaneous variable vehicle power for a scalar action."""
        offload_ratio = float(offload_ratio)
        veh_cpu_freq = self._to_nonnegative_scalar(veh_cpu_freq, "veh_cpu_freq")
        tx_power = self._to_nonnegative_scalar(tx_power, "tx_power")

        if not (0.0 <= offload_ratio <= 1.0):
            raise ValueError("offload_ratio must lie in [0, 1].")

        local_compute_power = self.kappa_v * np.power(veh_cpu_freq, 3.0) if offload_ratio < 1.0 else 0.0
        active_tx_power = self.tx_power_amplifier_coef * tx_power if offload_ratio > 0.0 else 0.0
        vehicle_total_power = local_compute_power + active_tx_power

        return {
            "P_comp_veh": float(local_compute_power),
            "P_tx_active": float(active_tx_power),
            "P_veh_total": float(vehicle_total_power),
        }

    def compute_vehicle_energy(self, offload_ratio, veh_cpu_freq, tx_power, T_local, T_trans):
        """Compute scalar vehicle-side task energy in Joules.

        `T_trans` must be the effective UL delay T_ul, including protocol
        overhead.  AP/UAV-to-edge fronthaul delay must not be included here.
        """
        result = self.compute_vehicle_energy_vectorized(
            offload_ratio=np.asarray([offload_ratio], dtype=float),
            veh_cpu_freq=veh_cpu_freq,
            tx_power=np.asarray([tx_power], dtype=float),
            T_local=np.asarray([T_local], dtype=float),
            T_trans=np.asarray([T_trans], dtype=float),
        )
        return {k: (float(v[0]) if isinstance(v, np.ndarray) else float(v)) for k, v in result.items()}

    def compute_vehicle_energy_vectorized(
        self,
        offload_ratio,
        veh_cpu_freq,
        tx_power,
        T_local,
        T_trans,
        local_active=None,
        tx_active=None,
    ):
        """Vectorized vehicle-side task energy in Joules.

        Parameters are arrays of shape (V,), except veh_cpu_freq which may be a
        scalar.  `tx_active` should be the environment's offload-active mask so
        tiny thresholded offload actions do not create circuit energy.  T_trans
        is the effective UL delay T_ul and must already include (1 + v_u).
        """
        offload = np.asarray(offload_ratio, dtype=float).reshape(-1)
        tx_power = self._to_array(tx_power, "tx_power").reshape(offload.shape)
        T_local = self._to_array(T_local, "T_local").reshape(offload.shape)
        T_trans = self._to_array(T_trans, "T_trans").reshape(offload.shape)
        veh_cpu_freq = self._to_nonnegative_scalar(veh_cpu_freq, "veh_cpu_freq")

        if np.any((offload < 0.0) | (offload > 1.0)):
            raise ValueError("offload_ratio must lie in [0, 1].")

        if local_active is None:
            local_active = offload < 1.0 - 1e-12
        else:
            local_active = np.asarray(local_active, dtype=bool).reshape(offload.shape)
        if tx_active is None:
            tx_active = offload > 1e-12
        else:
            tx_active = np.asarray(tx_active, dtype=bool).reshape(offload.shape)

        local_dynamic_power = self.kappa_v * np.power(veh_cpu_freq, 3.0)
        E_local_dynamic = np.where(local_active, local_dynamic_power * T_local, 0.0)
        E_local_circuit = np.where(local_active, self.local_circuit_power_watt * T_local, 0.0)

        E_tx_radiated = np.where(tx_active, self.tx_power_amplifier_coef * tx_power * T_trans, 0.0)
        E_tx_circuit = np.where(tx_active, self.tx_circuit_power_watt * T_trans, 0.0)

        E_local = E_local_dynamic + E_local_circuit
        E_tx = E_tx_radiated + E_tx_circuit
        E_circuit = E_local_circuit + E_tx_circuit
        E_vehicle = E_local + E_tx

        return {
            "E_local_dynamic": E_local_dynamic,
            "E_local_circuit": E_local_circuit,
            "E_local": E_local,
            "E_tx_radiated": E_tx_radiated,
            "E_tx_circuit": E_tx_circuit,
            "E_tx": E_tx,
            "E_circuit": E_circuit,
            "E_vehicle": E_vehicle,
        }

    def compute_uav_cluster_dynamic_power(self, offload_ratio, uav_cluster_freqs):
        """Compute instantaneous dynamic compute power caused at a UAV cluster."""
        offload_ratio = float(offload_ratio)
        if not (0.0 <= offload_ratio <= 1.0):
            raise ValueError("offload_ratio must lie in [0, 1].")

        freqs = self._to_frequency_array(uav_cluster_freqs, "uav_cluster_freqs")
        per_uav_dynamic_power = np.where(
            offload_ratio > 0.0,
            self.kappa_u * np.power(freqs, 3.0),
            0.0,
        )
        cluster_total_power = np.sum(per_uav_dynamic_power, dtype=float)

        return {
            "P_comp_uav_each": per_uav_dynamic_power,
            "P_cluster_total": float(cluster_total_power),
        }

    def get_power_penalty(self, vehicle_dynamic_power, uav_cluster_dynamic_power):
        """Return a system-level instantaneous variable-power penalty."""
        vehicle_dynamic_power = self._to_nonnegative_scalar(
            vehicle_dynamic_power, "vehicle_dynamic_power"
        )
        uav_cluster_dynamic_power = self._to_nonnegative_scalar(
            uav_cluster_dynamic_power, "uav_cluster_dynamic_power"
        )

        system_dynamic_power = vehicle_dynamic_power + uav_cluster_dynamic_power
        return {
            "P_sys": float(system_dynamic_power),
            "reward_adjustment": float(-system_dynamic_power),
        }
