"""Offline checks for the pinned inventory and the download transaction."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import fetch


def entry(payload=b"verified"):
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def spec(*names):
    return {"dataset": {"repo": fetch.REPOS["dataset"], "revision": "0" * 40,
                        "files": {name: entry() for name in names}}}


def fake_download(payload=b"verified", **request):
    target = Path(request["local_dir"]) / request["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return str(target)


class Inventory(unittest.TestCase):
    def test_scopes(self):
        full = fetch.plan("all")
        self.assertEqual({k: len(v["files"]) for k, v in full.items()}, {"model": 43, "dataset": 59})
        native = fetch.plan("dsec-native")
        self.assertEqual(set(native), {"dataset"})
        data = native["dataset"]["files"]
        self.assertEqual(len(data), 27)
        self.assertEqual(sum(k.startswith("annotations/") for k in data), 9)
        self.assertEqual(
            {k for k in data if not k.startswith("annotations/")},
            {"README.md", "LAYOUT.md", "tools/unpack.py", "contents.json", "media/evaluation/index.json"}
            | {f"media/evaluation/evaluation-{i:03d}.tar" for i in range(13)},
        )
        for scale in ("3B", "7B"):
            subset = fetch.plan("dsec-" + scale.lower())
            self.assertEqual(subset["dataset"], native["dataset"])
            names = {
                "README.md", "manifest.json", "NOTICE.txt", "LICENSES/Apache-2.0.txt",
                "LICENSES/Qwen-3B.txt", "paper/shared/exposure_gate.pt", f"paper/{scale}/kl_strong.pt",
                f"paper/{scale}/lora/adapter_model.safetensors", f"paper/{scale}/lora/adapter_config.json",
            }
            self.assertEqual(subset["model"]["files"], {k: full["model"]["files"][k] for k in names})
        with self.assertRaises(ValueError):
            fetch.plan("other")

    def test_stage_downloads(self):
        full = fetch.plan("all")
        alignment = fetch.plan("alignment")
        self.assertEqual(alignment, {"dataset": fetch.plan("gate-paper")["dataset"]})
        self.assertEqual(sum(k.endswith(".tar") for k in alignment["dataset"]["files"]), 16)
        training = fetch.plan("training")
        self.assertEqual(training["dataset"], full["dataset"])
        self.assertEqual(set(training["model"]["files"]), {
            "README.md", "manifest.json", "NOTICE.txt", "LICENSES/Apache-2.0.txt",
            "LICENSES/Qwen-3B.txt", "tools/install_initializers.py",
        })
        evaluation = fetch.plan("dsec-all")
        self.assertEqual(evaluation["model"], full["model"])
        self.assertEqual(evaluation["dataset"], fetch.plan("dsec-native")["dataset"])

    def test_shared_gates_only(self):
        model = fetch.plan("all")["model"]
        names = {
            "README.md", "manifest.json", "NOTICE.txt", "lineage.json",
            "LICENSES/Apache-2.0.txt", "LICENSES/Qwen-3B.txt",
            "paper/shared/exposure_gate.pt", "seed43/shared/exposure_gate.pt",
        }
        with patch.object(fetch, "local_index", wraps=fetch.local_index) as index:
            gates = fetch.plan("shared-gates")
        index.assert_called_once_with("checkpoints/manifest.json", model["files"]["manifest.json"])
        self.assertEqual(gates, {"model": {**model, "files": {n: model["files"][n] for n in names}}})

    def test_gate_training_scopes(self):
        full = fetch.plan("all")
        dataset = {
            "README.md", "LAYOUT.md", "contents.json", "tools/unpack.py",
            "annotations/dsec/gamma.json", "annotations/dsec/v0.json",
            "annotations/dsec/media_manifest.json", "annotations/dsec/questions_original.json",
            "annotations/mvbench/media_manifest.json", "annotations/star/media_manifest.json",
            "annotations/training/schedule_20261013.json", "annotations/training/schedule_43.json",
            "annotations/training/training_samples.json",
            "media/train/index.json", "media/val/index.json",
        }
        dataset.update(f"media/train/train-{i:03d}.tar" for i in range(14))
        dataset.update(f"media/val/val-{i:03d}.tar" for i in range(2))
        for scope, run in (("gate-paper", "paper"), ("gate-seed43", "seed43")):
            with self.subTest(scope=scope):
                model = {
                    "README.md", "manifest.json", "NOTICE.txt", "lineage.json",
                    "LICENSES/Apache-2.0.txt", "LICENSES/Qwen-3B.txt",
                    f"{run}/3B/stage1.pt", f"{run}/3B/kl_medium.pt",
                }
                expected = {
                    kind: {**full[kind], "files": {name: full[kind]["files"][name] for name in names}}
                    for kind, names in (("dataset", dataset), ("model", model))
                }
                self.assertEqual(fetch.plan(scope), expected)

    def test_inconsistent_indexes(self):
        inventory = fetch.ROOT / "docs/artifacts.json"
        release = json.loads(inventory.read_bytes())
        for kind, name in (("model", "paper/3B/kl_strong.pt"), ("model", "manifest.json"),
                           ("dataset", "annotations/dsec/gamma.json"), ("dataset", "annotations.sha256.json")):
            with self.subTest(name=name):
                altered = json.loads(json.dumps(release))
                altered[kind]["files"][name]["sha256"] = "a" * 64
                original = Path.read_bytes
                with patch.object(Path, "read_bytes", lambda p: json.dumps(altered).encode()
                                  if p == inventory else original(p)):
                    with self.assertRaises(ValueError):
                        fetch.plan("all")


class LocalFetch(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve() / "artifacts"
        self.data = self.root / "dataset"

    def test_missing_and_verify_are_read_only(self):
        config = spec("first.bin", "nested/second.bin")
        with self.assertRaises(FileNotFoundError):
            fetch.fetch(self.root, config)
        self.assertFalse(self.root.exists())
        self.data.mkdir(parents=True)
        (self.data / "first.bin").write_bytes(b"verified")
        download = Mock(side_effect=fake_download)
        self.assertEqual(fetch.fetch(self.root, config, download), 1)
        download.assert_called_once()
        request = download.call_args.kwargs
        self.assertEqual(request["repo_id"], fetch.REPOS["dataset"])
        self.assertEqual(request["repo_type"], "dataset")
        self.assertEqual(request["revision"], "0" * 40)
        self.assertEqual(request["filename"], "nested/second.bin")
        self.assertNotIn("token", request)
        self.assertEqual(fetch.fetch(self.root, config), 0)
        self.assertEqual(fetch.fetch(self.root, config, download), 0)
        download.assert_called_once()

    def test_preflight_checks_later_conflicts(self):
        self.data.mkdir(parents=True)
        for i, (name, payload) in enumerate([
            ("bad_size.bin", b"short"), ("bad_hash.bin", b"modified"), ("blocked/child.bin", b"x")
        ]):
            with self.subTest(name=name):
                conflict = self.data / name.split("/")[0]
                conflict.write_bytes(payload)
                download = Mock()
                with self.assertRaises(ValueError):
                    fetch.fetch(self.root, spec(f"first{i}", name), download)
                self.assertEqual(conflict.read_bytes(), payload)
                download.assert_not_called()

    def test_paths(self):
        for path in ("../outside", "/absolute", "x/../../outside", "x//child", "x/./child",
                     "a\\b", "C:/absolute", "CON.txt", "name.", ".cache/huggingface"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    fetch.fetch(self.root, spec("first", path), fake_download)
        for names in (("Alias", "alias"), ("folder", "folder/file")):
            with self.assertRaises(ValueError):
                fetch.fetch(self.root, spec(*names), fake_download)
        with self.assertRaises(ValueError):
            fetch.fetch(self.root, {"../escape": spec("file")["dataset"]}, fake_download)
        self.assertFalse(self.root.exists())

    def test_invalid_repository_and_metadata(self):
        for key, value in (("repo", "other/repo"), ("revision", "main"), ("sha256", "not-a-digest"),
                           ("bytes", -1), ("bytes", True)):
            config = spec("first", "second")
            record = config["dataset"]
            if key in record:
                record[key] = value
            else:
                record["files"]["second"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                fetch.fetch(self.root, config, fake_download)
        self.assertFalse(self.root.exists())

    def test_symlink_escape(self):
        self.data.mkdir(parents=True)
        outside = self.root.parent / "other"
        outside.mkdir()
        context = nullcontext()
        try:
            (self.data / "redirect").symlink_to(outside, target_is_directory=True)
        except OSError:
            # Windows without developer mode can forbid symlink creation. Simulate
            # the redirected resolution and exercise the same preflight decision.
            resolve = Path.resolve
            context = patch.object(Path, "resolve", lambda p: outside / "file"
                                   if p == self.data / "redirect/file" else resolve(p))
        with context, self.assertRaises(ValueError):
            fetch.fetch(self.root, spec("first", "redirect/file"), fake_download)
        self.assertFalse((outside / "file").exists())
        self.assertFalse((self.data / "first").exists())

    def test_corrupt_download_can_be_retried(self):
        config = spec("file")
        for value in (b"corrupt!", b"x"):
            with self.assertRaises(ValueError):
                fetch.fetch(self.root, config, lambda **kw: fake_download(value, **kw))
            self.assertFalse((self.data / "file").exists())
        self.assertEqual(fetch.fetch(self.root, config, fake_download), 1)
        self.assertEqual((self.data / "file").read_bytes(), b"verified")

    def test_concurrent_creation_is_preserved(self):
        def race(**request):
            (self.data / "file").write_bytes(b"concurrent")
            return fake_download(**request)

        with self.assertRaises(FileExistsError):
            fetch.fetch(self.root, spec("file"), race)
        self.assertEqual((self.data / "file").read_bytes(), b"concurrent")
