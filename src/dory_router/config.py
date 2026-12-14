"""Load and validate the project configuration from a TOML file."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

# shortcut: assumes an editable install (`pip install -e .`) run from the repo checkout;
# switch to a --config CLI flag if this is ever installed as a normal package.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.toml"
SUPPORTED_LOOPS = frozenset({1, 2, 3, 4})  # what Dory's model card allows
KV_CACHE_MODES = frozenset({"per_loop", "last_loop"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class ConfigError(ValueError):
    """Raised when the config file is missing a key or has an invalid value."""


@dataclass(frozen=True)
class Config:
    """All settings the rest of the code reads. Built only via `load_config`."""

    model_path: Path
    runs_dir: Path
    raw_data_dir: Path
    server_exe: Path
    host: str
    port: int
    ctx_size: int
    loop_counts: tuple[int, ...]
    kv_cache_mode: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    max_tokens: int
    subset_seed: int
    work_s: float
    rest_s: float
    pause_at_c: int
    resume_at_c: int
    cv_folds: int
    max_accuracy_drop_pts: float


def _get(table: dict[str, Any], section: str, key: str) -> Any:
    """Return table[section][key] or raise a ConfigError naming the missing key."""
    try:
        return table[section][key]
    except KeyError:
        raise ConfigError(f"missing config key [{section}] {key}") from None


def _resolve(path_str: str) -> Path:
    """Turn a config path into an absolute path, relative to the repo root."""
    path = Path(path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read the TOML file at `path` and return a validated Config.

    Paths are not required to exist yet (the model or server may be set up later);
    code that uses them checks existence and gives a clear error at that point.
    """
    with path.open("rb") as f:
        raw = tomllib.load(f)

    counts = _get(raw, "loops", "counts")
    if not isinstance(counts, list):
        raise ConfigError(f"[loops] counts must be a list like [1, 2, 3, 4], got {counts!r}")
    loops = tuple(counts)
    if not loops or not set(loops) <= SUPPORTED_LOOPS or len(set(loops)) != len(loops):
        raise ConfigError(f"[loops] counts must be distinct values from {{1,2,3,4}}, got {loops}")
    kv_mode = _get(raw, "loops", "kv_cache_mode")
    if kv_mode not in KV_CACHE_MODES:
        raise ConfigError(f"[loops] kv_cache_mode must be one of {sorted(KV_CACHE_MODES)}")
    host = _get(raw, "server", "host")
    # llama-server has no authentication, so it must never listen beyond this machine.
    if host not in LOOPBACK_HOSTS:
        raise ConfigError(f"[server] host must be one of {sorted(LOOPBACK_HOSTS)}, got {host!r}")
    port = int(_get(raw, "server", "port"))
    if not 1 <= port <= 65535:
        raise ConfigError(f"[server] port out of range: {port}")
    ctx_size = int(_get(raw, "server", "ctx_size"))
    max_tokens = int(_get(raw, "sampling", "max_tokens"))
    if not 0 < max_tokens < ctx_size:
        raise ConfigError(f"[sampling] max_tokens ({max_tokens}) must be > 0 and < ctx_size")
    work_h = float(_get(raw, "pacing", "work_hours"))
    rest_h = float(_get(raw, "pacing", "rest_hours"))
    pause_at_c = int(_get(raw, "pacing", "pause_at_c"))
    resume_at_c = int(_get(raw, "pacing", "resume_at_c"))
    if work_h <= 0:
        raise ConfigError(f"[pacing] work_hours must be > 0, got {work_h}")
    if rest_h < 0:
        raise ConfigError(f"[pacing] rest_hours must be >= 0, got {rest_h}")
    if not resume_at_c < pause_at_c:
        raise ConfigError(f"[pacing] resume_at_c ({resume_at_c}) must be below pause_at_c")
    cv_folds = int(_get(raw, "router", "cv_folds"))
    max_drop = float(_get(raw, "router", "max_accuracy_drop_pts"))
    if cv_folds < 2:
        raise ConfigError(f"[router] cv_folds must be >= 2, got {cv_folds}")
    if max_drop < 0:
        raise ConfigError(f"[router] max_accuracy_drop_pts must be >= 0, got {max_drop}")

    return Config(
        model_path=_resolve(_get(raw, "model", "path")),
        runs_dir=_resolve(_get(raw, "paths", "runs_dir")),
        raw_data_dir=_resolve(_get(raw, "paths", "raw_data_dir")),
        server_exe=_resolve(_get(raw, "server", "exe")),
        host=host,
        port=port,
        ctx_size=ctx_size,
        loop_counts=tuple(sorted(loops)),
        kv_cache_mode=kv_mode,
        temperature=float(_get(raw, "sampling", "temperature")),
        top_p=float(_get(raw, "sampling", "top_p")),
        top_k=int(_get(raw, "sampling", "top_k")),
        min_p=float(_get(raw, "sampling", "min_p")),
        max_tokens=max_tokens,
        subset_seed=int(_get(raw, "data", "subset_seed")),
        work_s=work_h * 3600,
        rest_s=rest_h * 3600,
        pause_at_c=pause_at_c,
        resume_at_c=resume_at_c,
        cv_folds=cv_folds,
        max_accuracy_drop_pts=max_drop,
    )
