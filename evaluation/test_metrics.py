"""Run with python -m unittest evaluation.test_metrics from the release root."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .__main__ import STAR_SUBSET, index_outputs, read_samples, star_paper_ids
from .metrics import counting_metrics, dsec_options, score_dsec, score_video_mcq
from .parsers import parse_counts, parse_options


class ScoringTests(unittest.TestCase):
    def test_snapshot_binding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "copy.json"
            rows = [{"id": "sample", "enabled": True, "gt": [1, 2, 3]}]
            path.write_bytes(json.dumps({"samples": rows}).encode())
            hashes = {"dsec/gamma.json": hashlib.sha256(path.read_bytes()).hexdigest()}
            (root / "annotations.sha256.json").write_bytes(json.dumps(hashes).encode())
            with patch("evaluation.__main__.DATASETS", root):
                self.assertEqual(read_samples(path, "dsec/gamma.json"), rows)
                rows[0]["enabled"] = False
                path.write_bytes(json.dumps({"samples": rows}).encode())
                with self.assertRaisesRegex(ValueError, "Annotation changed"):
                    read_samples(path, "dsec/gamma.json")

    def test_count_formats(self):
        for text in (
            "Answer: [2, 0, 1].", "2.0；0；1", "2 0 1", "2、0、1",
            "bicycles: 1; people: 0; motor vehicles: 2", "3 categories: 2,0,1",
        ):
            self.assertEqual(parse_counts(text), (2, 0, 1), text)
        for text in ("0:00 1", "2,0", "2.5,0,1", "-2,0,1", "2,0,1 or 3,0,1", ""):
            self.assertIsNone(parse_counts(text), text)

    def test_invalid_count_is_wrong_but_excluded_from_mae(self):
        samples = [{"id": "x", "enabled": True, "ratios": [1, 2],
                    "gt": [1, 2, 3], "category_enabled": [True, False, True]}]
        metrics = counting_metrics(samples, {("x", 1): (1, 8, 5), ("x", 2): None})
        self.assertEqual(metrics, {"acc": 0.25, "mae": 1, "n": 4, "valid": 2,
                                   "joint_acc": 0, "joint_n": 2})
        self.assertIsNone(counting_metrics(samples, {("x", 1): None, ("x", 2): None})["mae"])

    def test_options(self):
        self.assertEqual(parse_options("AB,C;B"), {"A", "B", "C"})
        self.assertEqual(parse_options("Answer: C."), {"C"})
        self.assertEqual(parse_options("E"), set())
        self.assertEqual(parse_options("E", mvbench=True), {"E"})
        sample = {"id": "s", "ratios": [1], "questions": {"mcq": {"gt": ["A", "B"]}}}
        metrics = dsec_options([sample], {("s", 1, "mcq"): "A"}, "mcq")
        self.assertEqual(metrics["acc"], 0)
        self.assertEqual(metrics["f1"], 2 / 3)

    def test_snapshot_targets_are_independent(self):
        tasks = ("mcq", "spatial", "temporal_comparison")
        questions = {name: {"gt": ["A"]} for name in tasks}
        questions["counting"] = {"gt": [1, 2, 3]}
        sample = {"id": "s", "ratios": [1], "questions": questions}
        snapshot = {"id": "s", "ratios": [1], "enabled": True,
                    "category_enabled": [True, True, False], "gt": [0, 2, 3]}
        outputs = {("s", 1, name): "A" for name in tasks}
        outputs["s", 1, "counting"] = "1,2,3"
        result = score_dsec([sample], outputs, [snapshot], [snapshot])
        self.assertEqual(result["all57"]["acc"], 1.0)
        self.assertEqual(result["gamma"]["acc"], 0.5)
        self.assertEqual(result["v0"]["n"], 2)

    def test_complete_keys(self):
        samples = [{"id": "s", "ratios": [1]}]
        row = {"sample_id": "s", "ratio": 1, "task": "mcq", "output": "A"}
        for rows in ([], [row, row], [dict(row, ratio=2)]):
            with self.assertRaises(ValueError):
                index_outputs(samples, rows, ("mcq",))

    def test_source_count_and_task_macro(self):
        samples = [
            {"id": name, "ratios": [1, 2], "group": name[0], "source_sequence": "video",
             "questions": {"mcq": {"gt": ["A"]}}, "known_star_trainval_overlap": False}
            for name in ("a1", "a2", "b1")
        ]
        outputs = {(s["id"], r, "mcq"): "A" if s["group"] == "a" else "C"
                   for s in samples for r in s["ratios"]}
        result = score_video_mcq(samples, outputs, mvbench=True)["overall"]
        self.assertEqual(result["source_videos"], 1)
        self.assertEqual(result["qa"], 3)
        self.assertEqual(result["acc"], 2 / 3)
        self.assertEqual(result["macro_acc"], 0.5)

    def test_paper_subset_cannot_change_full_score(self):
        hashes = json.loads(STAR_SUBSET.read_bytes())["sample_sha256"]
        self.assertEqual(len(set(hashes)), 415)
        with self.assertRaisesRegex(ValueError, "does not match"):
            star_paper_ids([])
        samples = [
            {"id": name, "ratios": [1], "group": "Interaction", "source_sequence": name,
             "questions": {"mcq": {"gt": ["A"]}}}
            for name in ("clip1", "clip2")
        ]
        outputs = {("clip1", 1, "mcq"): "A", ("clip2", 1, "mcq"): "D"}
        full = score_video_mcq(samples, outputs, mvbench=False)
        result = score_video_mcq(samples, outputs, mvbench=False, paper_ids={"clip1"})
        self.assertEqual(result.pop("paper_selected415")["acc"], 1.0)
        self.assertEqual(result, full)
