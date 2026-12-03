import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def guard_output(path: Path, force: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {path}. Pass --force to replace it.")


def save_checkpoint(path: Path, model: torch.nn.Module, architecture: str,
                    metadata: dict[str, Any], force: bool = False) -> None:
    guard_output(path, force)
    torch.save({"state_dict": model.state_dict(), "architecture": architecture,
                "metadata": metadata}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    from src.models import MODEL_REGISTRY

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train the model first.")
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint format: {path}")
    architecture = payload.get("architecture")
    if architecture not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture '{architecture}' in {path}")
    model_kwargs = payload.get("metadata", {}).get("model_kwargs", {})
    model = MODEL_REGISTRY[architecture](**model_kwargs).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metadata", {})


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
