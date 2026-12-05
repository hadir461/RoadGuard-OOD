"""Synthetic smoke data only: fake nonempty images, never real RDD2022 files.

Image decoding is deliberately outside this module's contract. Temporary fixtures
exercise file integrity, YOLO labels and independent copies without Pillow.
"""

import copy
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src.pipeline import data


class PipelineDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="roadguard-synthetic-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / data.SOURCE
        self.output = self.root / data.OUTPUT
        self.parameters = {
            "pipeline": {"profile": "smoke", "output_dir": data.OUTPUT,
                         "scientific_comparison": False, "promote_model": False},
            "data": {"source": data.SOURCE, "train_split": "train", "val_split": "val",
                     "train_images": 4, "val_images": 4, "seed": 42,
                     "classes": list(data.CLASSES)},
        }
        self.metadata = {"names": list(data.CLASSES), "train": "images/train", "val": "images/val"}
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (self.source / kind / split).mkdir(parents=True)
            for index in range(8):
                self.add_pair(split, index, f"{index % 4} 0.5 0.5 0.2 0.4\n")
        self.write_params()
        self.write_metadata()

    def add_pair(self, split, index, label):
        name = f"synthetic_{split}_{index:03}"
        image = self.source / "images" / split / (name + ".jpg")
        annotation = self.source / "labels" / split / (name + ".txt")
        image.write_bytes(f"SYNTHETIC nondecoded image {split}/{index}".encode())
        annotation.write_text(label, encoding="utf-8")
        return image, annotation

    def write_params(self, parameters=None):
        (self.root / "params.yaml").write_text(
            yaml.safe_dump(self.parameters if parameters is None else parameters), encoding="utf-8")

    def write_metadata(self):
        (self.source / "data.yaml").write_text(yaml.safe_dump(self.metadata), encoding="utf-8")

    def config(self):
        return data.load_config(root=self.root)

    def report_path(self):
        return self.output / "data_validation.json"

    def snapshot(self, base):
        return {p.relative_to(base).as_posix():
                (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode,
                 p.stat().st_ino, p.stat().st_nlink)
                for p in base.rglob("*") if p.is_file()}

    def test_configuration_reads_counts_and_seed(self):
        self.parameters["data"].update(train_images=5, val_images=6, seed=123)
        self.write_params()
        config = self.config()
        self.assertEqual((config.train_images, config.val_images, config.seed), (5, 6, 123))
        self.assertEqual(config.source, self.source)
        self.assertEqual(config.output, self.output)

    def test_configuration_refuses_other_profiles_paths_and_flags(self):
        cases = [("pipeline", "profile", "science"), ("pipeline", "output_dir", "../manual"),
                 ("pipeline", "scientific_comparison", True), ("pipeline", "promote_model", True),
                 ("pipeline", "promote_model", "false"), ("pipeline", "scientific_comparison", 0),
                 ("data", "source", "data/raw/RDD2022"), ("data", "val_split", "test_ood"),
                 ("data", "train_split", "val"), ("data", "classes", list(reversed(data.CLASSES)))]
        for section, key, value in cases:
            with self.subTest(section=section, key=key, value=value):
                parameters = copy.deepcopy(self.parameters)
                parameters[section][key] = value
                self.write_params(parameters)
                with self.assertRaises(data.DataError):
                    self.config()

    def test_configuration_refuses_missing_unknown_or_invalid_data_parameters(self):
        for key, value in [("train_images", 0), ("val_images", -1), ("train_images", True),
                           ("train_images", 4.0), ("seed", False), ("seed", -1),
                           ("seed", 2**32), ("unknown", 1)]:
            with self.subTest(key=key, value=value):
                parameters = copy.deepcopy(self.parameters)
                parameters["data"][key] = value
                self.write_params(parameters)
                with self.assertRaises(data.DataError):
                    self.config()
        del self.parameters["data"]["seed"]
        self.write_params()
        with self.assertRaises(data.DataError):
            self.config()

    def test_yaml_safe_loading(self):
        for text in ["!!python/object/apply:os.getcwd []", "[not, a, mapping]", "data: ["]:
            with self.subTest(text=text):
                (self.root / "params.yaml").write_text(text, encoding="utf-8")
                with self.assertRaises(data.DataError):
                    self.config()

    def test_valid_pairs_statistics_and_no_extra_domains_read(self):
        # These forbidden domains contain invalid files and must never be read.
        for domain in ("Norway", "Czech"):
            path = self.source / domain
            path.mkdir()
            (path / "invalid.txt").write_text("NOT A LABEL", encoding="utf-8")
        report = data.validate(self.config(), check_only=True)
        self.assertEqual(report["source"]["total"]["images"], 16)
        self.assertEqual(report["source"]["total"]["labels"], 16)
        self.assertEqual(report["source"]["total"]["objects"], 16)
        for name in data.CLASSES:
            self.assertEqual(report["source"]["train"]["per_class"][name], {"instances": 2, "images": 2})
        self.assertFalse(report["checks"]["image_decoding_performed"])
        self.assertFalse(report["checks"]["near_duplicates_checked"])
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_data_yaml_names_paths_and_optional_class_mapping(self):
        self.metadata["names"] = dict(enumerate(data.CLASSES))
        self.metadata.update(nc=4, path=".")
        self.write_metadata()
        data.validate(self.config(), check_only=True)
        for key, value in [("names", ["D10", "D00", "D20", "D40"]),
                           ("train", "../images/train"), ("path", "C:/personal"),
                           ("test", "images/test"), ("nc", True)]:
            with self.subTest(key=key):
                original = copy.deepcopy(self.metadata)
                self.metadata[key] = value
                self.write_metadata()
                with self.assertRaises(data.DataError):
                    data.validate(self.config(), check_only=True)
                self.metadata = original

    def test_missing_label(self):
        next((self.source / "labels/train").glob("*.txt")).unlink()
        with self.assertRaisesRegex(data.DataError, "missing labels"):
            data.validate(self.config(), check_only=True)
        self.assertFalse(self.output.exists())

    def test_missing_image(self):
        next((self.source / "images/val").glob("*.jpg")).unlink()
        with self.assertRaisesRegex(data.DataError, "missing images"):
            data.validate(self.config(), check_only=True)

    def test_empty_labels_are_accepted(self):
        self.add_pair("train", 0, "")
        self.add_pair("val", 0, " \n\t\n")
        report = data.validate(self.config(), check_only=True)
        self.assertEqual(report["source"]["total"]["empty_labels"], 2)
        self.assertEqual(data.label_counts(b"", "synthetic.txt"), [0, 0, 0, 0])

    def test_ambiguous_image_names(self):
        image = next((self.source / "images/train").glob("*.jpg"))
        image.with_suffix(".png").write_bytes(b"SYNTHETIC duplicate stem")
        with self.assertRaisesRegex(data.DataError, "Ambiguous filename"):
            data.validate(self.config(), check_only=True)

    def test_pairing_requires_mirrored_directories(self):
        label = next((self.source / "labels/train").glob("*.txt"))
        subdirectory = label.parent / "nested"
        subdirectory.mkdir()
        label.rename(subdirectory / label.name)
        with self.assertRaisesRegex(data.DataError, "directory pairing"):
            data.validate(self.config(), check_only=True)

    def test_enumeration_errors_cannot_silently_skip_input_files(self):
        def inaccessible(*args, **kwargs):
            kwargs["onerror"](PermissionError("SYNTHETIC unreadable directory"))
            return iter(())

        with patch.object(data.os, "walk", side_effect=inaccessible):
            with self.assertRaisesRegex(data.DataError, "Unable to enumerate"):
                data.validate(self.config(), check_only=True)

    def test_invalid_integer_classes(self):
        for class_id in ("-1", "4", "1.0", "D00", "nan"):
            with self.subTest(class_id=class_id), self.assertRaises(data.DataError):
                data.label_counts(f"{class_id} 0.5 0.5 0.2 0.2".encode(), "synthetic.txt")

    def test_five_values_coordinates_finite_normalized_and_positive(self):
        invalid = ["0 0.5 0.5 0.2", "0 0.5 0.5 0.2 0.2 extra",
                   "0 nan 0.5 0.2 0.2", "0 0.5 inf 0.2 0.2", "0 0.5 0.5 -inf 0.2",
                   "0 -0.1 0.5 0.2 0.2", "0 1.1 0.5 0.2 0.2", "0 0.5 0.5 0 0.2",
                   "0 0.5 0.5 0.2 -0.1", "0 0.5 0.5 0.2 0", "0 0.05 0.5 0.2 0.2",
                   "0 nope 0.5 0.2 0.2"]
        for line in invalid:
            with self.subTest(line=line), self.assertRaises(data.DataError):
                data.label_counts(line.encode(), "synthetic.txt")

    def test_rounding_tolerance_only_for_derived_corners(self):
        self.assertEqual(data.label_counts(b"0 0.0999999 0.5 0.2 0.2", "synthetic.txt"), [1, 0, 0, 0])
        with self.assertRaises(data.DataError):
            data.label_counts(b"0 0.09999 0.5 0.2 0.2", "synthetic.txt")
        with self.assertRaises(data.DataError):
            data.label_counts(b"0 -0.0000001 0.5 0.2 0.2", "synthetic.txt")

    def test_invalid_annotation_is_detected_in_dataset(self):
        self.add_pair("val", 0, "9 0.5 0.5 0.2 0.2")
        with self.assertRaises(data.DataError):
            data.validate(self.config(), check_only=True)

    def test_zero_byte_image_refused_without_claiming_decoding(self):
        next((self.source / "images/train").glob("*.jpg")).write_bytes(b"")
        with self.assertRaisesRegex(data.DataError, "Zero-byte image"):
            data.validate(self.config(), check_only=True)

    def test_selection_determinism_exact_32_16_and_class_coverage(self):
        for split, count in (("train", 48), ("val", 28)):
            for index in range(8, count):
                self.add_pair(split, index, f"{index % 4} 0.5 0.5 0.2 0.4")
        self.parameters["data"].update(train_images=32, val_images=16)
        self.write_params()
        state = random.getstate()
        first = data.validate(self.config(), check_only=True)
        second = data.validate(self.config(), check_only=True)
        self.assertEqual(first, second)
        self.assertEqual(random.getstate(), state)
        for split, count in (("train", 32), ("val", 16)):
            stats = first["selection"][split]
            self.assertEqual(stats["images"], count)
            self.assertTrue(all(stats["per_class"][name]["images"] > 0 for name in data.CLASSES))
            selected = first["selected_files"][split]
            self.assertTrue(all(row["image"].startswith(f"images/{split}/") for row in selected))
            self.assertEqual(data.select_records(list(reversed(first["source_inventory"][split])), count, 42), selected)

    def test_selection_impossible_coverage_and_excessive_budget(self):
        records, _ = data.inspect_dataset(self.source)
        for rows, count in [(records["train"], 1), (records["train"], 9),
                            ([r for r in records["train"] if not r["class_counts"][3]], 4)]:
            with self.subTest(count=count, length=len(rows)), self.assertRaises(data.DataError):
                data.select_records(rows, count, 42)

    def test_cover_finds_single_multiclass_image(self):
        self.add_pair("train", 8, "\n".join(f"{i} 0.5 0.5 0.2 0.2" for i in range(4)))
        records, _ = data.inspect_dataset(self.source)
        selected = data.select_records(records["train"], 1, 42)
        self.assertEqual(selected[0]["class_counts"], [1, 1, 1, 1])

    def test_common_train_val_names_refused(self):
        image = next((self.source / "images/train").glob("*.jpg"))
        (self.source / "images/val" / image.name).write_bytes(b"SYNTHETIC common name")
        (self.source / "labels/val" / (image.stem + ".txt")).write_bytes(b"")
        with self.assertRaisesRegex(data.DataError, "Common train/val"):
            data.validate(self.config(), check_only=True)

    def test_prepare_independent_copies_relative_yaml_and_source_preservation(self):
        self.add_pair("train", 8, "")
        self.parameters["data"].update(train_images=9, val_images=8)
        self.write_params()
        before = self.snapshot(self.source)
        config = self.config()
        report = data.validate(config)
        report_bytes = self.report_path().read_bytes()
        result = data.prepare(config)
        destination = self.root / result["dataset"]
        copied, _ = data.inspect_dataset(destination)
        self.assertEqual(copied, report["selected_files"])
        for split in ("train", "val"):
            for row in copied[split]:
                for kind in ("image", "label"):
                    self.assertFalse(os.path.samefile(self.source / row[kind], destination / row[kind]))
                    self.assertEqual((self.source / row[kind]).read_bytes(), (destination / row[kind]).read_bytes())
        self.assertEqual(yaml.safe_load((destination / "data.yaml").read_text(encoding="utf-8")), self.metadata)
        self.assertEqual(self.snapshot(self.source), before)
        self.assertEqual(self.report_path().read_bytes(), report_bytes)
        self.assertEqual(list(self.output.glob(".dataset-*")), [])

    def test_refuses_manual_report_and_dataset_overwrite(self):
        config = self.config()
        data.validate(config)
        before = self.report_path().read_bytes()
        with self.assertRaisesRegex(data.DataError, "overwrite"):
            data.validate(config)
        destination = self.output / "dataset"
        destination.mkdir()
        marker = destination / "manual.txt"
        marker.write_text("KEEP", encoding="utf-8")
        with self.assertRaisesRegex(data.DataError, "overwrite"):
            data.prepare(config)
        self.assertEqual(marker.read_text(encoding="utf-8"), "KEEP")
        self.assertEqual(self.report_path().read_bytes(), before)

    def test_unsafe_paths_and_linked_output_refused(self):
        for path in ("../outside", "/absolute", "C:/personal", "C:personal", "folder\\file",
                     "folder/../file", "folder//file", "folder/file.", "NUL.txt", "folder/file:stream"):
            with self.subTest(path=path), self.assertRaises(data.DataError):
                data.safe_path(self.root, path)
        with patch.object(data, "_linked", side_effect=lambda p: p == self.output):
            with self.assertRaisesRegex(data.DataError, "Symlinks"):
                self.config()
        with self.assertRaises(data.DataError):
            data.load_config("../params.yaml", root=self.root)

    def test_hardlinked_source_refused(self):
        image = next((self.source / "images/train").glob("*.jpg"))
        os.link(image, self.root / "synthetic-hardlink.jpg")
        with self.assertRaisesRegex(data.DataError, "hardlinks"):
            data.validate(self.config(), check_only=True)

    def test_report_missing_invalid_and_inconsistent_refused(self):
        config = self.config()
        with self.assertRaises(data.DataError):
            data.prepare(config)
        report = data.validate(config)
        for corrupt in ("not json", "[]", json.dumps({**report, "schema_version": 999})):
            with self.subTest(corrupt=corrupt[:20]):
                self.report_path().write_text(corrupt, encoding="utf-8")
                with self.assertRaises(data.DataError):
                    data.prepare(config)
                self.assertFalse((self.output / "dataset").exists())
        report["selected_files"]["train"][0]["image"] = "../outside.jpg"
        self.report_path().write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(data.DataError):
            data.prepare(config)

    def test_stale_source_image_label_and_yaml_refused(self):
        config = self.config()
        report = data.validate(config)
        selected = {r["image"] for r in report["selected_files"]["train"]}
        unselected = next(r for r in report["source_inventory"]["train"] if r["image"] not in selected)
        for relative, replacement in [(unselected["image"], b"SYNTHETIC changed unselected image"),
                                       (unselected["label"], b"0 0.5 0.5 0.1 0.1\n"),
                                       ("data.yaml", (self.source / "data.yaml").read_bytes() + b"\n")]:
            with self.subTest(relative=relative):
                path = self.source / relative
                before = path.read_bytes()
                path.write_bytes(replacement)
                with self.assertRaisesRegex(data.DataError, "Obsolete or inconsistent"):
                    data.prepare(config)
                path.write_bytes(before)
        self.assertFalse((self.output / "dataset").exists())

    def test_changed_parameters_refused(self):
        config = self.config()
        data.validate(config)
        self.parameters["data"]["seed"] = 43
        self.write_params()
        with self.assertRaisesRegex(data.DataError, "Parameters changed"):
            data.prepare(config)
        with self.assertRaisesRegex(data.DataError, "Obsolete or inconsistent"):
            data.prepare(self.config())

    def test_copy_failure_cleans_private_temporary_directory(self):
        config = self.config()
        data.validate(config)
        before = self.snapshot(self.source)
        original_copy = data.shutil.copy2
        calls = []

        def fail_after_one_copy(*args, **kwargs):
            calls.append(args)
            if len(calls) == 2:
                raise OSError("Synthetic copy failure")
            return original_copy(*args, **kwargs)

        with patch.object(data.shutil, "copy2", side_effect=fail_after_one_copy):
            with self.assertRaisesRegex(data.DataError, "Preparation failed"):
                data.prepare(config)
        self.assertEqual(list(self.output.glob(".dataset-*")), [])
        self.assertFalse((self.output / "dataset").exists())
        self.assertEqual(self.snapshot(self.source), before)
        self.assertTrue(self.report_path().is_file())

    def test_copy_hash_mismatch_cleans_private_temporary_directory(self):
        config = self.config()
        data.validate(config)
        before = self.snapshot(self.source)

        def corrupt_copy(original, copied, **kwargs):
            copied.write_bytes(b"SYNTHETIC corrupt copy")

        with patch.object(data.shutil, "copy2", side_effect=corrupt_copy):
            with self.assertRaisesRegex(data.DataError, "integrity mismatch"):
                data.prepare(config)
        self.assertEqual(list(self.output.glob(".dataset-*")), [])
        self.assertEqual(self.snapshot(self.source), before)

    def test_check_only_creates_nothing_and_cli_is_read_only(self):
        before = self.snapshot(self.root)
        with patch.object(data, "REPO_ROOT", self.root), patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(data.main(["validate", "--params", "params.yaml", "--check-only"]), 0)
        self.assertTrue(json.loads(stdout.getvalue())["check_only"])
        self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(self.root), before)

    def test_check_only_preserves_existing_report_and_dataset(self):
        config = self.config()
        data.validate(config)
        data.prepare(config)
        before = self.snapshot(self.root)
        data.validate(config, check_only=True)
        self.assertEqual(self.snapshot(self.root), before)

    def test_cli_invalid_label_and_prepare_check_only_fail(self):
        self.add_pair("train", 0, "4 0.5 0.5 0.1 0.1")
        with patch.object(data, "REPO_ROOT", self.root), patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(data.main(["validate", "--check-only"]), 1)
            with self.assertRaises(SystemExit) as caught:
                data.main(["prepare", "--check-only"])
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
