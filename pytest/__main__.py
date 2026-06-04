"""A tiny offline test runner compatible with ``python -m pytest``.

This project skeleton does not depend on the external pytest package at
bootstrap time. The local runner discovers ``test_*.py`` modules and runs
top-level ``test_*`` callables so the repository can be validated in
restricted environments.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path


def main() -> int:
    """Run lightweight test discovery against the local ``tests`` directory."""
    project_root = Path(__file__).resolve().parent.parent
    src_dir = project_root / "src"
    tests_dir = project_root / "tests"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    requested_paths = [Path(arg) for arg in sys.argv[1:] if not arg.startswith("-")]
    test_files = _resolve_test_files(project_root=project_root, tests_dir=tests_dir, requested_paths=requested_paths)

    failures: list[str] = []
    total = 0

    for test_file in test_files:
        module_name = f"tests.{test_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, test_file)
        if spec is None or spec.loader is None:
            failures.append(f"{module_name}: failed to load module spec")
            continue

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        for name, obj in inspect.getmembers(module):
            if name.startswith("test_") and callable(obj):
                total += 1
                try:
                    obj()
                    print(f"PASS {module_name}::{name}")
                except Exception as exc:  # pragma: no cover - exercised by failures
                    failures.append(f"{module_name}::{name} -> {exc!r}")
                    print(f"FAIL {module_name}::{name}")

    print()
    if failures:
        print(f"{len(failures)} failed, {total - len(failures)} passed")
        for failure in failures:
            print(failure)
        return 1

    print(f"{total} passed")
    return 0


def _resolve_test_files(
    project_root: Path,
    tests_dir: Path,
    requested_paths: list[Path],
) -> list[Path]:
    """Resolve command-line test paths into concrete test files."""
    if not requested_paths:
        return sorted(tests_dir.glob("test_*.py"))

    resolved: list[Path] = []
    for requested_path in requested_paths:
        candidate = requested_path
        if not candidate.is_absolute():
            candidate = project_root / candidate
        if candidate.is_dir():
            resolved.extend(sorted(candidate.glob("test_*.py")))
            continue
        resolved.append(candidate)
    return resolved


if __name__ == "__main__":
    raise SystemExit(main())
