import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from biostitch.models.dna_llm import DNALLMModel, _ratio_layer_indices
from biostitch.weights import (
    MANIFEST,
    apply_adapter,
    hash_map,
    read_adapter,
    save_adapter,
    select,
)
from smoke import make_models


class WeightTests(unittest.TestCase):
    def test_layer_numbers(self):
        self.assertEqual(_ratio_layer_indices(28), (6, 14, 22))
        self.assertEqual(_ratio_layer_indices(36), (7, 18, 29))
        self.assertEqual(_ratio_layer_indices(29)[1], 15)

    def test_shape_compatibility(self):

        records = json.loads(MANIFEST.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_models(root)
            for size, width, depth, heads, mlp in (
                ("1.7b", 2048, 28, 16, 6144),
                ("4b", 2560, 36, 32, 9728),
            ):
                cfg = Qwen3Config(
                    vocab_size=151936,
                    hidden_size=width,
                    num_hidden_layers=depth,
                    head_dim=128,
                    num_key_value_heads=8,
                    num_attention_heads=heads,
                    intermediate_size=mlp,
                    tie_word_embeddings=True,
                )
                for encoder, channels in (("nt", 1024), ("evo2", 1920)):
                    source = nn.Module()
                    source.config = SimpleNamespace(num_hidden_layers=29, hidden_size=channels)
                    with (
                        torch.device("meta"),
                        patch(
                            "biostitch.models.dna_llm.AutoModelForCausalLM.from_pretrained",
                            side_effect=lambda *args, cfg=cfg, **kwargs: Qwen3ForCausalLM(cfg),
                        ),
                        patch(
                            "biostitch.models.dna_llm.AutoModelForMaskedLM.from_pretrained",
                            return_value=source,
                        ),
                    ):
                        system = nn.Module()
                        system.model = DNALLMModel(
                            str(root / "qwen"), str(root / "encoder"), lora_r=32, lora_alpha=64
                        )
                    shapes = {k: list(v.shape) for k, v in select(system.state_dict(), 2).items()}
                    for case in (k for k in records if k.endswith(f"-{encoder}-{size}")):
                        self.assertEqual(hash_map(shapes), records[case]["shapes_sha256"], case)

    def test_partial_load_and_invalid_data_are_rejected(self):
        module = nn.Module()
        module.model = nn.Module()
        module.model.cross_attn = nn.Linear(3, 4)
        module.model.backbone = nn.Linear(3, 3)
        case = "vec-nt-1.7b"
        values = select(module.state_dict(), 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage.safetensors"
            save_adapter(values, path, case, 1)
            self.assertFalse(any("backbone" in k for k in read_adapter(path, case, 1)))
            apply_adapter(module, path, case, 1)
            with self.assertRaises(ValueError):
                apply_adapter(module, path, "vec-nt-4b", 1)
            with self.assertRaises(ValueError):
                apply_adapter(module, path, case, 2)
            with self.assertRaises(FileExistsError):
                save_adapter(values, path, case, 1)
            broken = Path(tmp) / "missing.safetensors"
            save_adapter({"model.cross_attn.weight": module.model.cross_attn.weight}, broken, case, 1)
            with self.assertRaises(ValueError):
                apply_adapter(module, broken, case, 1)
            save_file({"model.cross_attn.weight": torch.ones(3)}, str(Path(tmp) / "unknown.safetensors"))
            with self.assertRaises(ValueError):
                read_adapter(Path(tmp) / "unknown.safetensors", case, 1)
