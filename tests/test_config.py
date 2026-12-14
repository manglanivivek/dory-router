"""Tests for config loading and validation."""

from pathlib import Path

import pytest

from dory_router.config import REPO_ROOT, ConfigError, load_config

VALID = """
[model]
path = 'MODEL_PATH'
[paths]
runs_dir = "runs"
raw_data_dir = "data/raw"
[server]
exe = 'third_party\\llama-server.exe'
host = "127.0.0.1"
port = 8080
ctx_size = 4096
[loops]
counts = [4, 1, 2]
kv_cache_mode = "per_loop"
[sampling]
temperature = 1.0
top_p = 0.95
top_k = 0
min_p = 0.0
max_tokens = 2048
[data]
subset_seed = 0
[pacing]
work_hours = 5.0
rest_hours = 1.0
pause_at_c = 83
resume_at_c = 70
[router]
cv_folds = 5
max_accuracy_drop_pts = 1.0
"""


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_default_config_loads() -> None:
    cfg = load_config()
    assert cfg.loop_counts == (1, 2, 3, 4)


def test_valid_config(tmp_path: Path) -> None:
    model = tmp_path / "dory.gguf"  # absolute on every OS
    cfg = load_config(write(tmp_path, VALID.replace("MODEL_PATH", str(model))))
    assert cfg.loop_counts == (1, 2, 4)  # sorted
    assert cfg.model_path == model  # absolute paths are kept as-is
    assert cfg.server_exe == REPO_ROOT / "third_party" / "llama-server.exe"  # relative -> repo root
    assert cfg.port == 8080


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("counts = [4, 1, 2]", "counts = 2", "counts"),
        ("counts = [4, 1, 2]", "counts = [1, 5]", "counts"),
        ("counts = [4, 1, 2]", "counts = []", "counts"),
        ("counts = [4, 1, 2]", "counts = [1, 1]", "counts"),
        ('"per_loop"', '"every_loop"', "kv_cache_mode"),
        ("port = 8080", "port = 70000", "port"),
        ('host = "127.0.0.1"', 'host = "0.0.0.0"', "host"),  # never expose the server
        ("max_tokens = 2048", "", "max_tokens"),
        ("max_tokens = 2048", "max_tokens = 4096", "max_tokens"),  # == ctx_size, no room
        ("resume_at_c = 70", "resume_at_c = 90", "resume_at_c"),  # must cool below the pause
        ("work_hours = 5.0", "work_hours = 0", "work_hours"),
        ("rest_hours = 1.0", "rest_hours = -1", "rest_hours"),
        ("cv_folds = 5", "cv_folds = 1", "cv_folds"),
        ("max_accuracy_drop_pts = 1.0", "max_accuracy_drop_pts = -1", "max_accuracy_drop"),
    ],
)
def test_invalid_config(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, VALID.replace(old, new)))
