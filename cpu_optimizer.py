"""Convex edge-CPU allocation for the infrastructure subproblem.

Vehicle actions and server selections are fixed before this optimizer is called.
For each edge CPU k, it solves

    min_f sum_i max(T_local_i, T_radio_i + C_off_i / f_i)
    s.t.  sum_i f_i <= F_k, f_i >= f_min

The implementation uses the KKT structure of the convex problem instead of a
heavy generic solver. It is deterministic, dependency-free, and substantially
faster than calling CVXPY inside every environment step.
"""

from __future__ import annotations

import numpy as np


_EPS = 1e-12


def _allocate_one_cpu(total_freq_hz: float,
                      local_delay_s: np.ndarray,
                      radio_delay_s: np.ndarray,
                      offloaded_cycles: np.ndarray,
                      min_alloc_hz: float) -> np.ndarray:
    """Exact KKT allocation for one CPU's convex delay-minimisation problem."""
    total_freq_hz = float(max(total_freq_hz, 0.0))
    cycles = np.asarray(offloaded_cycles, dtype=float).reshape(-1)
    n = cycles.size
    alloc = np.zeros(n, dtype=float)
    if n == 0 or total_freq_hz <= 0.0:
        return alloc

    cycles = np.maximum(cycles, 0.0)
    positive = cycles > _EPS
    if not np.any(positive):
        return alloc

    # A hard global f_min can make a heavily loaded CPU infeasible.  We keep the
    # numerical floor but shrink it gracefully when too many active tasks arrive.
    active_count = int(np.sum(positive))
    floor = min(float(max(min_alloc_hz, 0.0)), total_freq_hz / max(active_count, 1))
    lower = np.where(positive, floor, 0.0)

    # If local completion is already the bottleneck, extra edge CPU beyond
    # c_i / (T_local - T_radio) no longer reduces max(T_local, T_offload).
    local = np.asarray(local_delay_s, dtype=float).reshape(-1)
    radio = np.asarray(radio_delay_s, dtype=float).reshape(-1)
    slack_to_local = local - radio
    upper = np.full(n, np.inf, dtype=float)
    plateau = positive & (slack_to_local > _EPS)
    upper[plateau] = cycles[plateau] / slack_to_local[plateau]
    upper = np.maximum(upper, lower)

    min_sum = float(np.sum(lower))
    if min_sum >= total_freq_hz - _EPS:
        # Oversubscribed even at the numerical floor: split all capacity among
        # active tasks in proportion to the floor/equal rule.
        alloc[positive] = total_freq_hz / active_count
        return alloc

    finite_upper = np.isfinite(upper)
    if np.all(finite_upper) and float(np.sum(upper)) <= total_freq_hz:
        # All tasks can reach the local-delay plateau.  Leaving capacity idle is
        # optimal because the constraint is <=, not equality.
        return upper

    def demand(lam: float) -> float:
        raw = np.sqrt(cycles / max(lam, _EPS))
        x = np.minimum(upper, np.maximum(lower, raw))
        x[~positive] = 0.0
        return float(np.sum(x))

    lo, hi = 0.0, 1.0
    while demand(hi) > total_freq_hz:
        hi *= 2.0
        if hi > 1e60:
            break

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if demand(mid) > total_freq_hz:
            lo = mid
        else:
            hi = mid

    lam = hi
    raw = np.sqrt(cycles / max(lam, _EPS))
    alloc = np.minimum(upper, np.maximum(lower, raw))
    alloc[~positive] = 0.0

    # Numerical correction: remove tiny excess from non-floor allocations.
    excess = float(np.sum(alloc) - total_freq_hz)
    if excess > 1e-6:
        adjustable = positive & (alloc > lower + 1e-9)
        if np.any(adjustable):
            alloc[adjustable] -= excess * alloc[adjustable] / float(np.sum(alloc[adjustable]))
            alloc = np.maximum(alloc, lower)
    return alloc


def optimise_edge_cpu_completion_delay(edge_cpu_freqs_hz,
                                        edge_cpu_assignments,
                                        local_delays_s,
                                        radio_delays_s,
                                        offloaded_cycles,
                                        active_mask=None,
                                        min_alloc_hz=1e7):
    """Allocate edge CPU frequencies after vehicle actions are fixed.

    Parameters
    ----------
    edge_cpu_freqs_hz : array, shape (K,)
        CPU capacities in cycles/s.
    edge_cpu_assignments : array, shape (V,)
        Vehicle-selected edge CPU indices. Inactive vehicles may use -1.
    local_delays_s, radio_delays_s, offloaded_cycles : arrays, shape (V,)
        Constants induced by current vehicle actions and channels.
    active_mask : array, shape (V,), optional
        True for vehicles with an offloaded subtask.
    min_alloc_hz : float
        Numerical floor; automatically reduced under overload.

    Returns
    -------
    dict with allocation and diagnostics.
    """
    edge_cpu_freqs_hz = np.asarray(edge_cpu_freqs_hz, dtype=float).reshape(-1)
    assignments = np.asarray(edge_cpu_assignments, dtype=int).reshape(-1)
    local_delays_s = np.asarray(local_delays_s, dtype=float).reshape(-1)
    radio_delays_s = np.asarray(radio_delays_s, dtype=float).reshape(-1)
    offloaded_cycles = np.asarray(offloaded_cycles, dtype=float).reshape(-1)

    V = assignments.size
    K = edge_cpu_freqs_hz.size
    if active_mask is None:
        active_mask = offloaded_cycles > _EPS
    else:
        active_mask = np.asarray(active_mask, dtype=bool).reshape(V)

    alloc_hz = np.zeros(V, dtype=float)
    loads = np.zeros(K, dtype=int)
    util = np.zeros(K, dtype=float)

    for k in range(K):
        idx = np.where((assignments == k) & active_mask & (offloaded_cycles > _EPS))[0]
        loads[k] = int(idx.size)
        if idx.size == 0:
            continue
        local_alloc = _allocate_one_cpu(
            total_freq_hz=float(edge_cpu_freqs_hz[k]),
            local_delay_s=local_delays_s[idx],
            radio_delay_s=radio_delays_s[idx],
            offloaded_cycles=offloaded_cycles[idx],
            min_alloc_hz=min_alloc_hz,
        )
        alloc_hz[idx] = local_alloc
        if edge_cpu_freqs_hz[k] > _EPS:
            util[k] = float(np.sum(local_alloc) / edge_cpu_freqs_hz[k])

    edge_compute_delay_s = np.zeros(V, dtype=float)
    mask = alloc_hz > _EPS
    edge_compute_delay_s[mask] = offloaded_cycles[mask] / alloc_hz[mask]
    edge_compute_delay_s[active_mask & ~mask] = np.inf

    completion_delay_s = np.maximum(local_delays_s, radio_delays_s + edge_compute_delay_s)

    return {
        "edge_cpu_alloc_hz": alloc_hz,
        "T_edge_compute_s": edge_compute_delay_s,
        "T_total_optimised_s": completion_delay_s,
        "edge_cpu_loads": loads,
        "edge_cpu_utilization": np.clip(util, 0.0, 1.0),
        "active_offload_count": int(np.sum(active_mask)),
    }
