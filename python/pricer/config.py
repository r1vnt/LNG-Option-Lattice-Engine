"""Configuration loading (config/model.yaml, config/tickers.yaml) and device/dtype selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from pricer.collectors.schemas import (
    ChainFilterConfig,
    CollectionConfig,
    ModelConfig,
    SpreadConfig,
    TreeConfig,
)

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CONFIG_PATH = DEFAULT_REPO_ROOT / "config" / "model.yaml"
DEFAULT_TICKERS_CONFIG_PATH = DEFAULT_REPO_ROOT / "config" / "tickers.yaml"


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``auto`` -> ``cuda`` when available, otherwise ``cpu``."""
    if isinstance(device, torch.device):
        return device
    normalized = str(device).strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
    return torch.device(normalized)


def resolve_dtype(dtype: str | torch.dtype = "float64") -> torch.dtype:
    """Resolve string dtype names ('float64', 'float32') into torch.dtype."""
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float64": torch.float64,
        "fp64": torch.float64,
        "double": torch.float64,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    key = str(dtype).strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(mapping)}")
    return mapping[key]


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_model_config(path: Path | str | None = None) -> ModelConfig:
    """Load typed ``ModelConfig`` from ``config/model.yaml``."""
    cfg_path = Path(path) if path is not None else DEFAULT_MODEL_CONFIG_PATH
    return ModelConfig.from_yaml(cfg_path)


def load_tickers_yaml(path: Path | str | None = None) -> dict[str, Any]:
    """Load raw ticker specification dictionary from ``config/tickers.yaml``."""
    cfg_path = Path(path) if path is not None else DEFAULT_TICKERS_CONFIG_PATH
    return load_yaml(cfg_path)


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Resolved model configuration together with live PyTorch device and dtype."""

    model: ModelConfig
    device: torch.device
    dtype: torch.dtype

    @property
    def tree(self) -> TreeConfig:
        return self.model.tree

    @property
    def chain_filters(self) -> ChainFilterConfig:
        return self.model.chain_filters

    @property
    def spread(self) -> SpreadConfig:
        return self.model.spread

    @property
    def collection(self) -> CollectionConfig:
        return self.model.to_collection_config()

    @classmethod
    def load(
        cls,
        model_path: Path | str | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
    ) -> RuntimeConfig:
        model = load_model_config(model_path)
        dev = resolve_device(device if device is not None else model.tree.device)
        dt = resolve_dtype(dtype if dtype is not None else model.tree.dtype)
        return cls(model=model, device=dev, dtype=dt)
