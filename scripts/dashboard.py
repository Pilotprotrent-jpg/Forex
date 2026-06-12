#!/usr/bin/env python3
"""Serve the local research dashboard.

    python scripts/dashboard.py            # http://127.0.0.1:8000
    python scripts/dashboard.py --port 9000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from forexbot.dashboard import serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--results", default="results",
                        help="directory of saved run records")
    args = parser.parse_args()
    serve(results_dir=args.results, port=args.port)


if __name__ == "__main__":
    main()
