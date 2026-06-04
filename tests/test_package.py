"""Package-level tests for QA-LLMScan."""

from qallmscan import __version__


def test_package_version_exists() -> None:
    """Package version should be defined."""
    assert __version__ == "0.1.0"
