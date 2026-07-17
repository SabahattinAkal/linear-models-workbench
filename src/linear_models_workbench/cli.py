"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import run_workbench


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="linear-models-workbench")
    parser.add_argument("--output", type=Path, default=Path("artifacts/local"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    print(json.dumps(run_workbench(args.output, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
