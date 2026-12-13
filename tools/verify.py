#!/usr/bin/env python3
"""Compatibility shim forwarding to `drivevla.tools.verify`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivevla.tools.verify import *  # noqa: F401,F403
from drivevla.tools.verify import main

if __name__ == "__main__":
    raise SystemExit(main())
