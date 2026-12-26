import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "biostitch-dna-v1"
PREFIXES = ("model.cross_attn.", "model.dual_fusion.")
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "adapters.json"


def select(state, stage):
    def keep(name):
        return name.startswith(PREFIXES) or (
            stage == 2 and name.startswith("model.text_model.") and ".lora_" in name
        )

    result = {name: value for name, value in state.items() if keep(name)}
    if not result:
        raise ValueError("No BioStitch parameters found")
    return result


def hash_map(mapping):
    return hashlib.sha256(
        json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def describe(tensors):
    shapes = {}
    hashes = {}
    nbytes = 0
    for name, value in tensors.items():
        t = value.detach().cpu().contiguous()
        if not t.is_floating_point() or not torch.isfinite(t).all().item():
            raise ValueError(f"Invalid or non-finite tensor: {name}")
        nbytes += t.numel() * t.element_size()
        shapes[name] = list(t.shape)
        hashes[name] = hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
    return {
        "tensors": len(tensors),
        "bytes": nbytes,
        "shapes_sha256": hash_map(shapes),
        "values_sha256": hash_map(hashes),
    }


def assert_paper(tensors, case):
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))[case]
    info = describe(tensors)
    for key, actual in info.items():
        if expected[key] != actual:
            raise ValueError(f"{case}: {key} differs from the selected paper checkpoint")
    return info


def save_adapter(tensors, path, case, stage):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if path.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors output name")

    copied = {k: v.detach().to(device="cpu", copy=True).contiguous() for k, v in tensors.items()}
    if set(select(copied, stage)) != set(copied):
        raise ValueError("Unexpected backbone or optimizer tensors")
    metadata = {"format": FORMAT, "case": case, "stage": str(stage)}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(copied, str(path), metadata=metadata)


def read_adapter(path, case, stage):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        if any(
            metadata.get(k) != v
            for k, v in {"format": FORMAT, "case": case, "stage": str(stage)}.items()
        ):
            raise ValueError(f"Expected a {case} stage {stage} adapter ({FORMAT})")
        return {name: f.get_tensor(name) for name in f.keys()}


def apply_adapter(module, path, case, stage):
    tensors = read_adapter(path, case, stage)
    expected = select(module.state_dict(), stage)
    if tensors.keys() != expected.keys():
        raise ValueError(
            f"Adapter key mismatch: missing={sorted(expected.keys() - tensors.keys())[:5]}, "
            f"extra={sorted(tensors.keys() - expected.keys())[:5]}"
        )
    for name, t in tensors.items():
        if t.shape != expected[name].shape or not t.is_floating_point() or not torch.isfinite(t).all():
            raise ValueError(f"Incompatible parameter: {name}")

    module.load_state_dict(tensors, strict=False)


def raw_checkpoint(path, case):

    path = Path(path)
    if path.is_dir():
        latest = path / "latest"
        tag = latest.read_text().strip() if latest.is_file() else "checkpoint"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError("Invalid DeepSpeed tag")
        path = path / tag / "mp_rank_00_model_states.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    snapshot = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = snapshot["module"] if "module" in snapshot else snapshot["state_dict"]
    tensors = select(state, 2)
    assert_paper(tensors, case)
    return tensors
