"""HD user-centric cell-free UAV uplink rate model."""

from __future__ import annotations

import numpy as np


def compute_hd_cellfree_uplink_rates(
    access_channels,
    serving_matrix,
    tx_powers_watt,
    active_mask,
    bandwidth_hz,
    noise_psd_w_per_hz,
    receiver="mrc",
    hd_ul_fraction=1.0,
    regularization_eps=1e-12,
):
    """Compute uplink rates from joint receiving over each vehicle cluster."""
    H = np.asarray(access_channels, dtype=np.complex128)
    if H.ndim != 3:
        raise ValueError("access_channels must have shape (V, U, M)")
    V, U, M = H.shape
    serving_matrix = np.asarray(serving_matrix, dtype=bool)
    if serving_matrix.shape != (V, U):
        raise ValueError("serving_matrix shape must match access_channels[:, :, 0]")

    tx_powers_watt = np.asarray(tx_powers_watt, dtype=float).reshape(V)
    active_mask = np.asarray(active_mask, dtype=bool).reshape(V)
    bandwidth_hz = max(float(bandwidth_hz), 0.0)
    noise_psd_w_per_hz = max(float(noise_psd_w_per_hz), 0.0)
    hd_ul_fraction = float(np.clip(hd_ul_fraction, 0.0, 1.0))
    eps = max(float(regularization_eps), 1e-30)
    receiver_type = str(receiver).lower()
    if receiver_type not in {"mrc", "mmse"}:
        raise ValueError("receiver must be 'mrc' or 'mmse'")

    rates = np.zeros(V, dtype=float)
    sinr = np.zeros(V, dtype=float)
    spectral_efficiency = np.zeros(V, dtype=float)
    useful_power = np.zeros(V, dtype=float)
    interference_power = np.zeros(V, dtype=float)
    noise_power = np.zeros(V, dtype=float)
    effective_bw = np.zeros(V, dtype=float)
    serving_antennas = np.zeros(V, dtype=float)

    active_users = np.where(active_mask & (tx_powers_watt > 0.0))[0]
    thermal_noise = noise_psd_w_per_hz * bandwidth_hz

    for i in active_users:
        serving_uavs = np.where(serving_matrix[i])[0]
        if serving_uavs.size == 0:
            continue

        cluster_channels = H[:, serving_uavs, :].reshape(V, serving_uavs.size * M)
        h_i = cluster_channels[i]
        antennas = int(h_i.size)
        serving_antennas[i] = antennas
        effective_bw[i] = bandwidth_hz

        if float(np.vdot(h_i, h_i).real) <= eps:
            continue

        if receiver_type == "mrc":
            combiner = h_i.copy()
        else:
            cov = thermal_noise * np.eye(antennas, dtype=np.complex128)
            for j in active_users:
                h_j = cluster_channels[j]
                cov += tx_powers_watt[j] * np.outer(h_j, np.conjugate(h_j))
            cov += eps * np.eye(antennas, dtype=np.complex128)
            try:
                combiner = np.linalg.solve(cov, h_i)
            except np.linalg.LinAlgError:
                combiner = np.linalg.pinv(cov) @ h_i

        combiner_norm_sq = float(np.vdot(combiner, combiner).real)
        if combiner_norm_sq <= eps:
            continue

        useful = tx_powers_watt[i] * float(np.abs(np.vdot(combiner, h_i)) ** 2)
        interference = 0.0
        for j in active_users:
            if j == i:
                continue
            h_j = cluster_channels[j]
            interference += tx_powers_watt[j] * float(np.abs(np.vdot(combiner, h_j)) ** 2)

        noise = thermal_noise * combiner_norm_sq
        sinr_i = useful / (interference + noise + eps)
        se_i = np.log2(1.0 + max(sinr_i, 0.0))

        useful_power[i] = useful
        interference_power[i] = interference
        noise_power[i] = noise
        sinr[i] = sinr_i
        spectral_efficiency[i] = se_i
        rates[i] = hd_ul_fraction * bandwidth_hz * se_i

    outputs = {
        "rates_bps": rates,
        "sinr": sinr,
        "spectral_efficiency_bpshz": spectral_efficiency,
        "useful_power_watt": useful_power,
        "interference_power_watt": interference_power,
        "noise_power_watt": noise_power,
        "effective_bandwidth_hz": effective_bw,
        "serving_antennas": serving_antennas,
        "receiver_type": receiver_type,
    }
    for key, value in list(outputs.items()):
        if isinstance(value, np.ndarray):
            outputs[key] = np.nan_to_num(value, nan=0.0, posinf=1e300, neginf=0.0)
    return outputs
