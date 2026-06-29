"""Unified multi-scheme entry point.

The cleaned repository currently supports only the proposal scheme. The registry
is intentionally kept so future schemes can reuse the same args, training
function, and CSV writer instead of introducing parallel entry points.
"""

from __future__ import annotations

import argparse
import os
from typing import Callable, Dict, List

from baselines.cellular import run_cellular_training
from baselines.dap_ddpg import run_dapddpg_training
from baselines.discrete_mappo import run_discrete_mappo_training
from baselines.heuristics import run_full_offload, run_local_only
from baselines.h_madrl import run_hmadrl_training
from common.config import add_shared_args
from common.proposal_training import (
    configure_runtime,
    make_result_tag,
    output_csv_path,
    run_proposal_training,
    write_unified_csv,
)


RUN_SCHEMES = ["proposal",
               "h_madrl",
              "dap_ddpg",
              "cellular",
               "mappo",
               "local_only"]


def _proposal_runner(args, device) -> List[Dict[str, float]]:
    return run_proposal_training(args, scheme_name="proposal", device=device)


def _hmadrl_runner(args, device) -> List[Dict[str, float]]:
    return run_hmadrl_training(args, scheme_name="h_madrl", device=device)


def _dapddpg_runner(args, device) -> List[Dict[str, float]]:
    return run_dapddpg_training(args, scheme_name="dap_ddpg", device=device)


def _cellular_runner(args, device) -> List[Dict[str, float]]:
    return run_cellular_training(args, scheme_name="cellular", device=device)


def _mappo_runner(args, device) -> List[Dict[str, float]]:
    return run_discrete_mappo_training(args, scheme_name="mappo", device=device)


def _local_only_runner(args, device) -> List[Dict[str, float]]:
    return run_local_only(args, scheme_name="local_only", device=device)


def _full_offload_runner(args, device) -> List[Dict[str, float]]:
    return run_full_offload(args, scheme_name="full_offload", device=device)


SCHEME_REGISTRY: Dict[str, Callable[..., List[Dict[str, float]]]] = {
    "proposal": _proposal_runner,
    "h_madrl": _hmadrl_runner,
    "dap_ddpg": _dapddpg_runner,
    "cellular": _cellular_runner,
    "mappo": _mappo_runner,
    "local_only": _local_only_runner,
    "full_offload": _full_offload_runner,
}

SCHEME_ALIASES = {
    "proposed": "proposal",
    "ucmec": "proposal",
    "clean": "proposal",
    "hmadrl": "h_madrl",
    "dapddpg": "dap_ddpg",
    "local": "local_only",
    "local-only": "local_only",
    "full-offload": "full_offload",
    "fulloffload": "full_offload",
}


def parse_schemes(raw_schemes) -> List[str]:
    schemes: List[str] = []
    for raw in raw_schemes:
        name = SCHEME_ALIASES.get(str(raw).strip().lower(), str(raw).strip().lower())
        if not name:
            continue
        if name not in SCHEME_REGISTRY:
            available = ", ".join(sorted(SCHEME_REGISTRY))
            raise ValueError(f"Unknown scheme '{name}'. Available schemes: {available}")
        if name not in schemes:
            schemes.append(name)
    return schemes


def parse_args():
    parser = argparse.ArgumentParser(description="Run D2 proposal comparisons.")
    add_shared_args(parser)
    parser.add_argument("--schemes", nargs="+", default=RUN_SCHEMES)
    return parser.parse_args()


def main():
    args = parse_args()
    schemes = parse_schemes(args.schemes)
    if not schemes:
        available = ", ".join(sorted(SCHEME_REGISTRY))
        raise ValueError(f"No schemes selected. Available schemes: {available}")

    project_root = os.path.dirname(os.path.abspath(__file__))
    device = configure_runtime(args, project_root)
    tag = make_result_tag(args)
    csv_path = output_csv_path(args, project_root, tag)

    print("=" * 90)
    print("D2 unified scheme runner")
    print(f"Project root: {project_root}")
    print(f"Device: {device}")
    print(f"Schemes: {', '.join(schemes)}")
    print(f"Episodes per scheme: {int(args.total_episodes)}")
    print(f"CSV: {csv_path}")
    print("=" * 90)

    all_records: List[Dict[str, float]] = []
    for scheme in schemes:
        print(f"\n>>> Running scheme: {scheme}")
        records = SCHEME_REGISTRY[scheme](args, device)
        all_records.extend(records)

    write_unified_csv(csv_path, all_records)
    print(f"Unified metrics CSV: {csv_path}")


if __name__ == "__main__":
    main()
