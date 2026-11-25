"""Synthetic images/XML/weights placeholders only; never use real datasets."""

import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from PIL import Image

from src.data.build_manifest import collect_manifest, write_reports
from src.data.prepare_yolo import prepare as prepare_v1, read_csv, sha
from src.data.build_test_package import build, load_frozen_tests, validate_existing, verify_sources, verify_zip
from src.data.kaggle_test_runtime import CLASSES, config, label_counts, prepare, validate


class TestPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name) / "SYNTHETIC Windows path with spaces"
        self.raw = self.base / "raw" / "RDD2022"
        self.source = self.base / "roadguard_v1"
        self.inventory = self.base / "inventory"
        self.output = self.base / "roadguard_tests_v1"
        self.reports = self.base / "reports_eval"
        self.archive = self.base / "test_package.zip"
        self.expected = None

    def fixtures(self):
        for country, count in (("India", 20), ("Japan", 20), ("Czech", 6)):
            for index in range(count):
                name = f"SYNTHETIC_{country}_{index:03}"
                image = self.raw / country / "train" / "images" / f"{name}.png"
                xml = self.raw / country / "train" / "annotations" / "xmls" / f"{name}.xml"
                image.parent.mkdir(parents=True, exist_ok=True)
                xml.parent.mkdir(parents=True, exist_ok=True)
                rng = random.Random(name)
                with Image.new("RGB", (32, 24)) as pixels:
                    pixels.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(768)])
                    pixels.save(image)
                names = () if index % 5 == 0 else (CLASSES[index % 4],)
                if index % 5 == 1:
                    names += ("D44",)
                objects = "".join(f"<object><name>{n}</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
                                  "<xmax>16</xmax><ymax>12</ymax></bndbox></object>" for n in names)
                xml.write_text(f"<annotation><filename>{image.name}</filename><size><width>32</width>"
                               f"<height>24</height></size>{objects}</annotation>", encoding="utf-8")
        rows, summary = collect_manifest(self.raw)
        write_reports(rows, summary, self.inventory)
        with contextlib.redirect_stdout(io.StringIO()):
            result = prepare_v1(self.raw, self.inventory, self.source, self.inventory)
        self.expected = {split: result["splits"][split]["images"] for split in ("test_id", "test_ood")}

    def run_build(self, output=None, reports=None, archive=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return build(self.source, self.inventory, output or self.output, reports or self.reports,
                         archive or self.archive, expected_counts=self.expected)

    def snapshot(self, roots):
        return {p: sha(p) for root in roots for p in root.rglob("*") if p.is_file()}

    def test_entire_frozen_tests_are_copied_without_changing_any_sources(self):
        self.fixtures()
        before = self.snapshot((self.raw, self.source, self.inventory))
        result = self.run_build()
        rows = read_csv(self.output / "manifest.csv")
        self.assertEqual(rows, load_frozen_tests(self.inventory, self.expected))
        self.assertEqual(before, self.snapshot((self.raw, self.source, self.inventory)))
        self.assertTrue(result["integrity"]["ok"])
        self.assertEqual(len(rows), sum(self.expected.values()))
        for row in rows:
            self.assertEqual(row["country"] == "Czech", row["split"] == "test_ood")
            for key in ("image_path", "label_path"):
                self.assertEqual((self.source / row[key]).read_bytes(), (self.output / row[key]).read_bytes())
        self.assertFalse((self.output / "images" / "train").exists())
        self.assertFalse((self.output / "images" / "val").exists())
        self.assertEqual(validate_existing(self.source, self.inventory, self.output, self.reports,
                                           self.archive, self.expected)["images"], len(rows))

    def test_configs_have_no_training_or_validation_data(self):
        for split in ("test_id", "test_ood"):
            value = config(split)
            self.assertEqual(value["train"], "")
            self.assertEqual(value["val"], "")
            self.assertEqual(value["test"], f"images/{split}")
            self.assertEqual(value["names"], list(CLASSES))
            self.assertNotIn("path", value)
        with self.assertRaises(ValueError):
            config("train_id")

    def test_runtime_creates_absolute_paths_and_is_idempotent_without_touching_package(self):
        self.fixtures()
        self.run_build()
        before = self.snapshot((self.output,))
        working = self.base / "SYNTHETIC kaggle working"
        result = prepare(self.output, working)
        self.assertEqual(result, prepare(self.output, working))
        for split, filename in result["configs"].items():
            self.assertEqual(json.loads(Path(filename).read_text()),
                             {**config(split), "path": self.output.resolve().as_posix()})
        self.assertEqual(before, self.snapshot((self.output,)))

    def test_label_classes_bounds_and_empty_negatives(self):
        self.assertEqual(label_counts(""), dict.fromkeys(CLASSES, 0))
        for index, name in enumerate(CLASSES):
            self.assertEqual(label_counts(f"{index} .5 .5 1 1\n")[name], 1)
        for text in ("4 .5 .5 .2 .2", "0 nan .5 .2 .2", "0 .99 .5 .1 .1", "0 .5 .5 0 .2",
                     "0 .5 .5 .2 -1", "0 .5 .5 .2", "0 1.1 .5 .2 .2"):
            with self.assertRaises(ValueError):
                label_counts(text)

    def test_wrong_frozen_counts_fail_instead_of_resplitting(self):
        self.fixtures()
        with self.assertRaisesRegex(ValueError, "cardinality"):
            load_frozen_tests(self.inventory)  # real defaults must reject this synthetic sample
        with self.assertRaisesRegex(ValueError, "cardinality"):
            load_frozen_tests(self.inventory, {"test_id": self.expected["test_id"] + 1, "test_ood": 6})

    def test_missing_original_test_manifest_row_is_rejected(self):
        self.fixtures()
        path = self.inventory / "test_id.csv"
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "Per-test"):
            load_frozen_tests(self.inventory, self.expected)

    def test_country_or_group_tampering_is_rejected(self):
        self.fixtures()
        path = self.inventory / "split_manifest.csv"
        text = path.read_text(encoding="utf-8-sig")
        first = read_csv(path)[0]
        path.write_text(text.replace(first["group_id"], "SYNTHETIC_fake_group", 1), encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "validated inventory"):
            load_frozen_tests(self.inventory, self.expected)

    def test_modified_source_image_fails_before_outputs_are_created(self):
        self.fixtures()
        rows = load_frozen_tests(self.inventory, self.expected)
        (self.source / rows[0]["image_path"]).write_bytes(b"SYNTHETIC corruption")
        with self.assertRaisesRegex(ValueError, "source SHA"):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_modified_source_label_is_not_rewritten_or_converted(self):
        self.fixtures()
        rows = load_frozen_tests(self.inventory, self.expected)
        (self.source / rows[0]["label_path"]).write_text("SYNTHETIC invalid")
        with self.assertRaisesRegex(ValueError, "source SHA"):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_copied_images_and_metadata_tampering_are_detected(self):
        self.fixtures()
        self.run_build()
        rows = read_csv(self.output / "manifest.csv")
        path = self.output / rows[0]["image_path"]
        original = path.read_bytes()
        path.write_bytes(b"SYNTHETIC changed")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            validate(self.output)
        path.write_bytes(original)
        (self.output / "test_id.yaml").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Metadata SHA"):
            validate(self.output)

    def test_any_extra_train_val_or_weights_file_is_rejected(self):
        self.fixtures()
        self.run_build()
        extra = self.output / "images" / "train" / "SYNTHETIC.txt"
        extra.parent.mkdir()
        extra.write_text("not image data")
        with self.assertRaisesRegex(ValueError, "Unexpected or missing"):
            validate(self.output)

    def test_copies_cannot_alias_source_files(self):
        self.fixtures()
        rows = load_frozen_tests(self.inventory, self.expected)
        with self.assertRaisesRegex(ValueError, "independent"):
            verify_sources(self.source, rows, copied=self.source)

    def test_reproduction_produces_identical_summary_and_zip(self):
        self.fixtures()
        self.run_build()
        second, reports, archive = self.base / "second package", self.base / "second reports", self.base / "second.zip"
        self.run_build(second, reports, archive)
        self.assertEqual(sha(self.archive), sha(archive))
        self.assertEqual((self.output / "summary.json").read_bytes(), (second / "summary.json").read_bytes())

    def test_zip_with_extra_training_file_is_rejected(self):
        self.fixtures()
        self.run_build()
        with zipfile.ZipFile(self.archive, "a") as package:
            package.writestr("roadguard_tests_v1/images/train/SYNTHETIC.txt", "synthetic")
        with self.assertRaisesRegex(ValueError, "ZIP entry list"):
            verify_zip(self.output, self.archive)

    def test_destinations_existing_or_inside_sources_are_refused(self):
        self.fixtures()
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_build()
        for path in (self.source / "bad", self.raw / "bad", self.inventory / "bad"):
            with self.assertRaisesRegex(ValueError, "outside"):
                self.run_build(output=path)

    def test_runtime_does_not_overwrite_package_or_different_config(self):
        self.fixtures()
        self.run_build()
        with self.assertRaisesRegex(ValueError, "separate"):
            prepare(self.output, self.output / "bad")
        working = self.base / "working"
        working.mkdir()
        path = working / "test_id.yaml"
        path.write_text("SYNTHETIC existing config")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            prepare(self.output, working)
        self.assertEqual(path.read_text(), "SYNTHETIC existing config")

    def test_documented_kaggle_cell_uses_standalone_helper(self):
        self.fixtures()
        self.run_build()
        text = (self.output / "KAGGLE.md").read_text(encoding="utf-8")
        cell = text.split("```python\n", 1)[1].split("```", 1)[0]
        cell = cell.replace('Path("/kaggle/input")', f"Path({str(self.base)!r})")
        working = self.base / "SYNTHETIC_KAGGLE_WORKING"
        cell = cell.replace('Path("/kaggle/working/roadguard_final_eval")', f"Path({str(working)!r})")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cell, "SYNTHETIC_KAGGLE_CELL", "exec"), {})
        self.assertEqual(json.loads((working / "test_ood.yaml").read_text())["test"], "images/test_ood")


if __name__ == "__main__":
    unittest.main()
