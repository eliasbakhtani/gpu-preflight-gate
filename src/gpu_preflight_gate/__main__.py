"""Module entrypoint for `python -m gpu_preflight_gate`."""

from __future__ import annotations

import sys

from gpu_preflight_gate.cli import main

if __name__ == "__main__":
    sys.exit(main())
