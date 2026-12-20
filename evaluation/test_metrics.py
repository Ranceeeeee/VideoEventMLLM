"""Run with python -m unittest evaluation.test_metrics from the release root."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .__main__ import STAR_SUBSET, index_outputs, read_samples, star_paper_ids
from .brightness import breakdown, main as brightness_main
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


class BrightnessTests(unittest.TestCase):
    """Synthetic targets reproduce the three real DSEC denominator sizes."""

    ratios = [0.05, 0.08, 0.1, 0.125, 0.2, 0.4, 0.5, 0.75, 1.0, 2, 3, 5, 7.5, 8, 10, 15, 20]

    def setUp(self):
        self.samples, self.gamma, self.v0, self.outputs = [], [], [], {}
        for i in range(57):
            sid = f"clip{i}"
            base = {"id": sid, "ratios": self.ratios}
            options = ("mcq", "spatial", "temporal_comparison")
            questions = {task: {"gt": ["A", "C"]} for task in options}
            questions["counting"] = {"gt": [1, 2, 3]}
            self.samples.append(dict(base, questions=questions))
            # Gamma has 26 two-category clips and 24 three-category clips.
            self.gamma.append(dict(base, enabled=i < 50, gt=[2 if i == 0 else 1, 2, 3],
                                   category_enabled=[True, i >= 26, True]))
            # v0 also has one enabled clip with no active categories.
            mask = [False] * 3 if i == 51 else [i >= 11, True, True]
            self.v0.append(dict(base, enabled=i < 52, gt=[1, 2, 6 if i == 0 else 3],
                                category_enabled=mask))
            for ratio in self.ratios:
                self.outputs[sid, ratio, "counting"] = "" if ratio == 20 else "1,2,3"
                for task in options:
                    self.outputs[sid, ratio, task] = "CA"
        self.outputs["clip0", 0.05, "counting"] = "2,7,3"
        self.outputs["clip1", 0.05, "counting"] = "invalid"
        self.outputs["clip51", 0.05, "counting"] = "5,6,7"
        self.outputs["clip0", 0.05, "mcq"] = "A"
        self.outputs["clip1", 20, "temporal_comparison"] = ""

    def test_brightness_denominators_and_errors(self):
        rows = breakdown(self.samples, self.outputs, self.gamma, self.v0)
        lookup = {(r["brightness"], r["task"]): r for r in rows}
        self.assertEqual(len(rows), 102)
        self.assertEqual(len(lookup), len(rows))
        sizes = {"all57": 171, "gamma": 124, "v0": 142,
                 "mcq": 57, "spatial": 57, "temporal_comparison": 57}
        for ratio in self.ratios:
            for task, size in sizes.items():
                row = lookup[ratio, task]
                self.assertEqual(row["n"], size)
                self.assertEqual(row["accuracy"], row["correct"] / size)
        self.assertEqual(lookup[0.05, "mcq"]["correct"], 56)
        self.assertEqual(lookup[0.05, "spatial"]["correct"], 57)
        self.assertEqual(lookup[20, "temporal_comparison"]["correct"], 56)
        for key, (correct, valid, error) in {
            (0.05, "all57"): (163, 168, 18),
            (0.05, "gamma"): (122, 122, 0),
            (0.05, "v0"): (138, 140, 8),
            (1, "all57"): (171, 171, 0),
            (1, "gamma"): (123, 124, 1),
            (1, "v0"): (141, 142, 3),
        }.items():
            row = lookup[key]
            self.assertEqual((row["correct"], row["valid"]), (correct, valid), key)
            self.assertAlmostEqual(row["mae"], error / valid, msg=key)
        for task in ("all57", "gamma", "v0"):
            row = lookup[20, task]
            self.assertEqual((row["correct"], row["valid"], row["mae"]), (0, 0, None))

    def test_invalid_brightness_grids(self):
        def grid(levels):
            return [dict(s, ratios=levels) for s in self.samples]

        cases = {
            "empty": ([], "57 clips"),
            "missing clip": (self.samples[:-1], "57 clips"),
            "missing ratio": (grid(self.ratios[:-1]), "17-level"),
            "repeated ratio": (grid(self.ratios[:-1] + [1]), "Repeated brightness"),
            "inconsistent order": (self.samples[:-1] + [dict(self.samples[-1], ratios=self.ratios[::-1])],
                                   "17-level"),
            "reversed order": (grid(self.ratios[::-1]), "original DSEC"),
            "substituted ratio": (grid(self.ratios[:-1] + [21]), "original DSEC"),
            "nonfinite": (grid(self.ratios[:-1] + [float("inf")]), "original DSEC"),
            "string": (grid(self.ratios[:-1] + ["20"]), "original DSEC"),
        }
        # True compares equal to 1.0, even in an otherwise valid later clip.
        levels = [True if x == 1 else x for x in self.ratios]
        cases["boolean"] = (self.samples[:-1] + [dict(self.samples[-1], ratios=levels)], "original DSEC")
        for label, (samples, message) in cases.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, message):
                breakdown(samples, self.outputs, self.gamma, self.v0)

    def test_validate_snapshots_before_slicing(self):
        self.gamma[0]["ratios"] = self.ratios[:-1]
        with self.assertRaisesRegex(ValueError, "gamma"):
            breakdown(self.samples, self.outputs, self.gamma, self.v0)
        self.gamma[0]["ratios"] = self.ratios
        self.v0[0]["category_enabled"] = [True, 1, True]
        with self.assertRaisesRegex(ValueError, "mask"):
            breakdown(self.samples, self.outputs, self.gamma, self.v0)

    def test_csv_with_frozen_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dsec").mkdir()
            hashes = {}
            for filename, version, samples in (
                ("questions_original", None, self.samples),
                ("gamma", "Gamma Counting", self.gamma),
                ("v0", "Counting v0", self.v0),
            ):
                name = f"dsec/{filename}.json"
                data = json.dumps(dict(version=version, samples=samples)).encode()
                (root / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            (root / "annotations.sha256.json").write_bytes(json.dumps(hashes).encode())
            predictions = root / "predictions.jsonl"
            with predictions.open("w", encoding="utf-8") as stream:
                for (sid, ratio, task), value in self.outputs.items():
                    item = dict(sample_id=sid, ratio=ratio, task=task, output=value or None)
                    stream.write(json.dumps(item) + "\n")
            argv = ["brightness", "--data", str(root), "--predictions", str(predictions)]
            output = root / "results.csv"
            with patch("evaluation.__main__.DATASETS", root):
                stdout = StringIO()
                with patch("sys.argv", argv), redirect_stdout(stdout):
                    brightness_main()
                with patch("sys.argv", argv + ["--output", str(output)]):
                    brightness_main()
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                        brightness_main()
            self.assertEqual(output.read_bytes(), stdout.getvalue().encode())
            rows = list(csv.DictReader(StringIO(stdout.getvalue())))
            self.assertEqual(len(rows), 102)
            selected = {r["task"]: r for r in rows if float(r["brightness"]) == 20}
            self.assertEqual(selected["gamma"]["valid"], "0")
            self.assertEqual(selected["gamma"]["mae"], "")
            self.assertEqual(selected["mcq"]["valid"], "")
            self.assertEqual(selected["mcq"]["mae"], "")
