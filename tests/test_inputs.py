import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import torch
from datasets import disable_progress_bars

from biostitch.dataset import load_splits
from biostitch.models.evo2_tokenizer import Evo2Tokenizer
from biostitch.training import decode_generation_continuations
from prepare import fingerprint
from smoke import make_inputs


class InputTests(unittest.TestCase):
    def test_requires_explicit_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            make_inputs(data, "vec")
            (data / "val.parquet").rename(data / "unavailable.parquet")
            with self.assertRaisesRegex(FileNotFoundError, "val.parquet"):
                load_splits("variant_effect_coding", data)

    def test_answer_is_hidden_at_test(self):
        disable_progress_bars()
        for task, dataset in (
            ("vec", "variant_effect_coding"),
            ("non_snv", "variant_effect_non_snv"),
            ("kegg", "kegg"),
        ):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                make_inputs(data, task)
                train, val, test, _ = load_splits(dataset, data)
                self.assertEqual([m["role"] for m in train[0]["prompt"]], ["user", "assistant"])
                self.assertEqual([m["role"] for m in test[0]["prompt"]], ["user"])
                self.assertEqual(len(test), 8 if task == "kegg" else 4)
                self.assertEqual(len(test), len(val))
                if task == "non_snv":
                    self.assertIn("example", train[0]["answer"])
                    self.assertEqual(test[0]["answer"], "pathogenic")

    def test_prompt_tokens_are_removed(self):
        proc = SimpleNamespace(batch_decode=lambda ids, **kwargs: ids.tolist())
        prompt = torch.tensor([[1, 2, 3], [3, 2, 1]])
        continuation = torch.tensor([[4, 5], [6, 7]])
        full = torch.cat([prompt, continuation], dim=1)
        self.assertEqual(decode_generation_continuations(proc, full, prompt), continuation.tolist())
        self.assertEqual(
            decode_generation_continuations(proc, continuation, prompt), continuation.tolist()
        )

    def test_evo2_center_truncation_and_padding(self):
        chars = SimpleNamespace(pad_id=0, eos_id=1, vocab_size=256, tokenize=lambda s: list(map(ord, s)))
        encoder = Evo2Tokenizer(chars)
        tokens = encoder(["ABCDEFGH", "CD"], padding=True, truncation=True, max_length=4)
        self.assertEqual(tokens.input_ids[0], list(map(ord, "CDEF")))
        self.assertEqual(tokens.input_ids[1], [0, 0, 67, 68])
        self.assertEqual(tokens.attention_mask[1], [0, 0, 1, 1])

    def test_fingerprint_tracks_order_and_content(self):
        original = pa.table({"row": [1, 2, 3], "text": ["alpha", "beta", "gamma"]})
        fields = ["row", "text"]
        self.assertNotEqual(fingerprint(original, fields), fingerprint(original.take([1, 0, 2]), fields))
        self.assertNotEqual(fingerprint(original, fields), fingerprint(original, fields[::-1]))
        self.assertEqual(
            fingerprint(original, fields), fingerprint(original.select(fields[::-1]), fields)
        )
