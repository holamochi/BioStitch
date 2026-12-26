import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from biostitch.config import CASES, selection, settings
from biostitch.metrics import (
    count_results,
    multiple_diseases,
    normalize_kegg,
    read_predictions,
    summarize,
)
from score import variant_table

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_table_rounding_order(self):
        rows = variant_table(json.loads((ROOT / "examples/paper_counts.json").read_text()))
        self.assertEqual([float(x) for x in rows["vec-nt-1.7b"][-2:]], [7.71, 9.61])
        self.assertEqual([float(x) for x in rows["Mean"]], [69.72, 71.44, 57.04, 56.16, 12.68, 15.27])

    def test_matrix_and_selection(self):
        self.assertEqual(len(CASES), 8)
        manifest = json.loads((ROOT / "data/adapters.json").read_text())
        self.assertEqual(set(manifest), set(CASES))
        for key, (task, encoder, size) in CASES.items():
            a, b = settings(key, 1), settings(key, 2)
            self.assertEqual(a["max_epochs"], 1)
            self.assertEqual(b["max_epochs"], 6)
            self.assertEqual(b["single_dna_source"], "mid")
            self.assertEqual(
                b["batch_size"] * b["devices"] * b["grad_accum"], 8 if task == "kegg" else 16
            )
            self.assertEqual(b["eval_batch_size"], b["batch_size"])
            self.assertEqual(selection(key), manifest[key]["selection"])
            self.assertEqual(manifest[key]["tensors"], 440 if size == "1.7b" else 552)
            if task != "kegg":
                self.assertEqual(encoder, "nt")
                self.assertEqual(manifest[key]["epoch_zero_based"], 5)
                self.assertFalse(b["merge_val_test_set"])
                self.assertTrue(b["test_final_ckpt"])
            else:
                self.assertTrue(b["merge_val_test_set"])
                self.assertFalse(b["test_final_ckpt"])

    def test_split_maps_are_partitions(self):
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        prompts = json.loads((ROOT / "data/vec_prompts.json").read_text())
        self.assertEqual(len(prompts), 50)
        for task in ("vec", "non_snv"):
            by_part = {name: [] for name in ("train", "val", "test")}
            with gzip.open(ROOT / f"data/{task}.csv.gz", "rt") as f:
                for r in csv.DictReader(f):
                    by_part[r["split"]].append(int(r["source_row"]))
                    if task == "vec":
                        self.assertIn("{chromosome}", prompts[int(r["template"])])
            for part, rows in by_part.items():
                self.assertEqual(len(rows), manifest[task]["prepared"][part]["rows"])
            self.assertEqual(
                sorted(by_part["train"] + by_part["val"]),
                list(range(manifest[task]["raw"]["train"]["rows"])),
            )
            self.assertEqual(by_part["test"], list(range(manifest[task]["raw"]["test"]["rows"])))

    def test_binary_containment_not_forced_choice(self):
        rows = read_predictions(ROOT / "examples/variants.csv")
        stats = summarize(count_results(rows, False))
        self.assertEqual([stats[k] for k in ("tp", "tn", "fp", "fn")], [2, 1, 1, 1])
        self.assertAlmostEqual(stats["f1"], 2 / 3)
        with self.assertRaises(ValueError):
            count_results([{"gt": "", "gen": "anything"}], False)

    def test_kegg_ovr_and_commitment(self):
        stats = summarize(count_results(read_predictions(ROOT / "examples/kegg.csv"), True))
        self.assertEqual(stats["num_classes"], 3)
        self.assertEqual(stats["multiple_diseases"], 1)
        self.assertAlmostEqual(stats["accuracy"], 0.75)
        self.assertAlmostEqual(stats["single_disease_accuracy"], 0.5)
        self.assertAlmostEqual(stats["micro_f1"], 2 / 3)
        self.assertEqual(normalize_kegg("Answer: X. Answer:   Y!?"), "y")
        self.assertFalse(multiple_diseases("Answer: alpha (type a and b)"))

    def test_index_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.csv"
            for second in (0, 2):
                path.write_text(f"index,gt,gen\n0,benign,benign\n{second},benign,benign\n")
                with self.assertRaises(ValueError):
                    read_predictions(path)

    def test_paper_replay(self):
        record = json.loads((ROOT / "examples/paper_counts.json").read_text())
        self.assertEqual(set(record), set(CASES))
        seen = 0
        for case, runs in record.items():
            self.assertEqual(set(runs), {"BioStitch", "BioReason"})
            for run in runs.values():
                scores = summarize(run["counts"])
                self.assertEqual(
                    scores["total"], {"vec": 1233, "non_snv": 873, "kegg": 290}[CASES[case][0]]
                )
                for k, v in run["paper_percent"].items():
                    self.assertEqual(round(100 * scores[k], 2), v, (case, k))
                    seen += 1
        self.assertEqual(seen, 50)
