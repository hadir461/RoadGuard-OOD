"""Synthetic ID-only fixtures; no real data/results/weights are used."""

import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image, UnidentifiedImageError

from src.data.build_manifest import collect_manifest, write_csv, write_reports
from src.data.prepare_yolo import prepare, read_csv, sha, write_json
from src.data.build_b0_subset import describe
from src.data.build_b2_fulltrain import (
    REQUIRED_ARGS, TRANSPORT_KEYS, build, load_id_records, read_b0_args,
    training_args, validate_existing, verify_output, verify_zip,
)


class B2FullTrainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name) / "SYNTHETIC Windows path with spaces"
        self.raw = self.base / "raw" / "RDD2022"
        self.inventory = self.base / "inventory"
        self.source = self.base / "v1"
        self.b0_dir = self.base / "B0 reference"
        self.b0_summary = self.b0_dir / "summary.json"
        self.b0_args = self.b0_dir / "args.yaml"
        self.output = self.base / "roadguard_b2_fulltrain"
        self.reports = self.base / "b2_reports"
        self.archive = self.base / "b2.zip"
        self.expected = None

    def fixtures(self):
        for country in ("India", "Japan"):
            for index in range(30):
                name = f"SYNTHETIC_{country}_{index:03}"
                image = self.raw / country / "train" / "images" / f"{name}.png"
                xml = self.raw / country / "train" / "annotations" / "xmls" / f"{name}.xml"
                image.parent.mkdir(parents=True, exist_ok=True)
                xml.parent.mkdir(parents=True, exist_ok=True)
                rng = random.Random(name)
                with Image.new("RGB", (32, 24)) as pixels:
                    pixels.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(768)])
                    pixels.save(image)
                names = () if index % 5 == 0 else (("D10", "D44") if index % 5 == 1 else ("D00", "D20", "D40"))
                objects = "".join(f"<object><name>{label}</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
                                  "<xmax>16</xmax><ymax>12</ymax></bndbox></object>" for label in names)
                xml.write_text(f"<annotation><filename>{image.name}</filename><size><width>32</width>"
                               f"<height>24</height></size>{objects}</annotation>", encoding="utf-8")
        rows, summary = collect_manifest(self.raw)
        write_reports(rows, summary, self.inventory)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(self.raw, self.inventory, self.source, self.inventory)
        self.b0_dir.mkdir()
        populations = {s: read_csv(self.inventory / f"{s}.csv") for s in ("train_id", "val_id")}
        self.expected = {s: len(rows) for s, rows in populations.items()}
        write_json(self.b0_summary, {
            "verification": {"ok": True}, "full_train": describe(populations["train_id"]),
            "validation_id": describe(populations["val_id"]),
            "input_report_sha256": {f"{s}.csv": sha(self.inventory / f"{s}.csv") for s in populations},
        })
        reference = {**REQUIRED_ARGS, "task": "detect", "mode": "train", "device": "0",
                     "data": "/kaggle/working/SYNTHETIC_B0.yaml", "name": "SYNTHETIC_B0",
                     "project": "/kaggle/working/roadguard_runs", "save_dir": "/kaggle/working/SYNTHETIC_B0",
                     "lrf": 0.01, "hsv_h": 0.015, "hsv_s": 0.7, "warmup_epochs": 3.0,
                     "amp": True, "deterministic": True, "cfg": None}
        self.b0_args.write_text("\n".join(f"{k}: {json.dumps(v)}" for k, v in reference.items()) + "\n", encoding="utf-8")

    def run_build(self, output=None, reports=None, archive=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return build(self.source, self.inventory, self.b0_summary, self.b0_args,
                         output or self.output, reports or self.reports, archive or self.archive, self.expected)

    def records(self):
        return load_id_records(self.inventory, self.b0_summary, self.expected)

    def snapshot(self, roots):
        return {p: sha(p) for root in roots for p in root.rglob("*") if p.is_file()}

    def test_entire_id_train_and_val_are_copied_without_source_changes(self):
        self.fixtures()
        before = self.snapshot((self.raw, self.source, self.inventory, self.b0_dir))
        result = self.run_build()
        self.assertEqual(read_csv(self.output / "manifest.csv"), self.records())
        self.assertEqual(before, self.snapshot((self.raw, self.source, self.inventory, self.b0_dir)))
        self.assertEqual(result["verification"]["pillow_decoded_images"], sum(self.expected.values()))
        for row in self.records():
            for key in ("image_path", "label_path"):
                self.assertEqual((self.output / row[key]).read_bytes(), (self.source / row[key]).read_bytes())

    def test_no_test_metadata_or_results_are_opened(self):
        self.fixtures()
        original_open = Path.open
        inventory = self.inventory.resolve()

        def guarded_open(path, *args, **kwargs):
            resolved = path.resolve()
            if (resolved.is_relative_to(inventory) and resolved.name not in {"train_id.csv", "val_id.csv"}) or any(
                name in resolved.parts for name in ("test_id", "test_ood")
            ):
                raise AssertionError(f"Test data/metadata must not be consulted: {path}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            self.run_build()
        with zipfile.ZipFile(self.archive) as archive:
            self.assertTrue(all("/images/test" not in name and "/labels/test" not in name for name in archive.namelist()))
        self.assertFalse((self.output / "images" / "test_id").exists())

    def test_all_b0_hyperparameters_are_preserved(self):
        self.fixtures()
        reference = read_b0_args(self.b0_args)
        result = training_args(reference)
        self.assertEqual({k: v for k, v in reference.items() if k not in TRANSPORT_KEYS},
                         {k: v for k, v in result.items() if k not in TRANSPORT_KEYS})
        self.assertEqual(result["hsv_v"], 0.40)
        self.assertEqual(result["model"], "yolo11n.pt")
        self.assertTrue(result["pretrained"])
        self.assertNotIn("save_dir", result)

    def test_critical_argument_change_and_unsupported_yaml_are_rejected(self):
        self.fixtures()
        original = self.b0_args.read_text()
        self.b0_args.write_text(original.replace("hsv_v: 0.4", "hsv_v: 0.65"))
        with self.assertRaisesRegex(ValueError, "hsv_v"):
            self.run_build()
        self.assertFalse(self.output.exists())
        for bad in (original + "epochs: 50\n", original + "nested: [1, 2]\n", original + "x:\n  y: 1\n"):
            self.b0_args.write_text(bad)
            with self.assertRaises(ValueError):
                read_b0_args(self.b0_args)

    def test_changed_manifest_is_rejected_before_export(self):
        self.fixtures()
        path = self.inventory / "train_id.csv"
        path.write_text(path.read_text(encoding="utf-8-sig") + "SYNTHETIC_extra\n", encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_production_counts_cannot_be_silently_replaced(self):
        self.fixtures()
        with self.assertRaisesRegex(ValueError, "cardinality"):
            load_id_records(self.inventory, self.b0_summary)

    def test_country_and_group_contamination_are_rejected(self):
        self.fixtures()
        path = self.inventory / "train_id.csv"
        rows = read_csv(path)
        rows[0]["country"] = "Czech"
        write_csv(path, tuple(rows[0]), rows)
        baseline = json.loads(self.b0_summary.read_text())
        baseline["input_report_sha256"][path.name] = sha(path)
        write_json(self.b0_summary, baseline)
        with self.assertRaisesRegex(ValueError, "country"):
            self.run_build()

    def test_source_corruption_stops_before_any_copy(self):
        self.fixtures()
        row = self.records()[0]
        (self.source / row["image_path"]).write_bytes(b"SYNTHETIC corruption")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_pillow_rejects_undecodable_image_even_with_matching_recorded_digest(self):
        self.fixtures()
        path = self.inventory / "train_id.csv"
        rows = read_csv(path)
        image = self.source / rows[0]["image_path"]
        image.write_bytes(b"SYNTHETIC not an image")
        rows[0]["image_sha256"] = sha(image)
        write_csv(path, tuple(rows[0]), rows)
        baseline = json.loads(self.b0_summary.read_text())
        baseline["input_report_sha256"][path.name] = sha(path)
        write_json(self.b0_summary, baseline)
        with self.assertRaises(UnidentifiedImageError):
            self.run_build()
        self.assertEqual(image.read_bytes(), b"SYNTHETIC not an image")

    def test_read_only_verification_and_metadata_tampering(self):
        self.fixtures()
        self.run_build()
        result = validate_existing(self.source, self.inventory, self.b0_summary, self.b0_args,
                                   self.output, self.reports, self.archive, self.expected)
        self.assertTrue(result["ok"])
        (self.output / "b2_train_args.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "B2 arguments"):
            verify_output(self.source, self.records(), self.output, read_b0_args(self.b0_args))

    def test_extra_test_file_or_zip_entry_is_rejected(self):
        self.fixtures()
        self.run_build()
        extra = self.output / "SYNTHETIC_test_file.txt"
        extra.write_text("SYNTHETIC")
        with self.assertRaisesRegex(ValueError, "Unexpected/missing package"):
            verify_output(self.source, self.records(), self.output, read_b0_args(self.b0_args))
        with zipfile.ZipFile(self.archive, "a") as archive:
            archive.writestr("roadguard_b2_fulltrain/images/test_ood/SYNTHETIC.txt", "SYNTHETIC")
        with self.assertRaisesRegex(ValueError, "ZIP entry"):
            verify_zip(self.output, self.archive)

    def test_existing_or_protected_destinations_are_refused(self):
        self.fixtures()
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_build()
        for dest in (self.raw / "bad", self.source / "bad", self.inventory / "bad", self.b0_dir / "bad"):
            with self.assertRaisesRegex(ValueError, "outside"):
                self.run_build(output=dest)

    def test_reproduction_creates_identical_zip(self):
        self.fixtures()
        self.run_build()
        self.run_build(self.base / "second dataset", self.base / "second reports", self.base / "second.zip")
        self.assertEqual(sha(self.archive), sha(self.base / "second.zip"))

    def test_documented_kaggle_cell_generates_runtime_paths_without_training(self):
        self.fixtures()
        self.run_build()
        doc = (self.output / "KAGGLE.md").read_text(encoding="utf-8")
        cell = doc.split("```python\n", 1)[1].split("```", 1)[0]
        working = self.base / "SYNTHETIC KAGGLE WORKING"
        cell = cell.replace('Path("/kaggle/input")', f"Path({str(self.base)!r})")
        cell = cell.replace('Path("/kaggle/working/roadguard_b2_fulltrain")', f"Path({str(working)!r})")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cell, "SYNTHETIC_KAGGLE_CELL", "exec"), {})
        args = json.loads((working / "b2_train_args.json").read_text())
        self.assertEqual(Path(args["data"]), (working / "data.yaml").resolve())
        self.assertEqual(args["model"], "yolo11n.pt")
        self.assertEqual(args["hsv_v"], 0.4)
        self.assertEqual(json.loads((working / "data.yaml").read_text())["path"], self.output.resolve().as_posix())


if __name__ == "__main__":
    unittest.main()
