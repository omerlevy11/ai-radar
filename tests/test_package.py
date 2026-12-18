import ai_radar


def test_package_exposes_version() -> None:
    assert ai_radar.__version__ == "0.1.0.dev0"
