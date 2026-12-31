#!/usr/bin/env python3
"""Create partially blinded local review packets and calculate human metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scholarlens.phase6c5_scoring import create_review_artifacts, write_score_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    packet = sub.add_parser("packet", help="create review_packet.json, private mapping, and blank scores.csv")
    packet.add_argument("--benchmark", type=Path, default=Path("evaluation/phase6c5/final"))
    packet.add_argument("--run-dir", type=Path, required=True)
    packet.add_argument("--output-dir", type=Path, required=True)
    packet.add_argument("--seed", type=int, required=True)
    score = sub.add_parser("score", help="validate human CSV and write deterministic metrics")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--packet", type=Path, required=True)
    score.add_argument("--mapping", type=Path, required=True)
    score.add_argument("--scores", type=Path, required=True)
    score.add_argument("--benchmark", type=Path, default=Path("evaluation/phase6c5/final"))
    score.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.command == "packet":
        result = create_review_artifacts(benchmark_root=args.benchmark, run_dir=args.run_dir,
            output_dir=args.output_dir, seed=args.seed)
    else:
        result = write_score_outputs(run_dir=args.run_dir, score_csv=args.scores,
            packet_path=args.packet, mapping_path=args.mapping, output_dir=args.output_dir,
            require_complete=args.require_complete, benchmark_root=args.benchmark)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
