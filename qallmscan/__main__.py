"""Repository-local module entry point for ``python -m qallmscan``."""

from qallmscan.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
