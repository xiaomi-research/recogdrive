"""Standalone unified evaluation CLI: `python -m drivevla.eval --checkpoint ... --benchmarks ...`."""

import sys

from drivevla.cli import main as cli_main


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    return cli_main(["eval", *args])


if __name__ == "__main__":
    raise SystemExit(main())
