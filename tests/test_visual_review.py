"""SYNTHETIC images and annotations only. No real sample or checkpoint is used."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image, ImageColor

from src.data.audit import CLASSES
from src.data.build_manifest import write_csv
from src.data.prepare_yolo import read_csv, sha, write_json
from src.analysis.visual_review import (
    CHECKPOINT, COLORS, REPORT_2_7A, annotate_features, load_candidates, parse_boxes,
    pixel_box, prediction_resources, run, select_sample, thumbnail_pair,
)


class VisualReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "SYNTHETIC Windows path with spaces"
        self.output = self.repo / "reports/domain_shift/visual_review"
        self.data = self.repo / "data/processed/roadguard_v1"

    def fixtures(self):
        inventory = self.repo / "reports/data_preparation"
        inventory.mkdir(parents=True)
        raw_rows, records = [], []
        for country in ("India", "Japan", "Czech"):
            for index in range(24):
                split, folder = ("test_ood", "test_ood") if country == "Czech" else ("val_id", "val")
                image_path, label_path = f"images/{folder}/SYNTHETIC_{country}_{index:02}.png", f"labels/{folder}/SYNTHETIC_{country}_{index:02}.txt"
                image, label = self.data / image_path, self.data / label_path
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                with Image.new("RGB", (64, 64), (80 + index, 80, 80)) as pixels:
                    pixels.save(image)
                if index % 8 == 0:
                    text = ""
                elif country == "Czech" and index % 4 == 2:
                    text = "2 0.5 0.5 0.1 0.1\n"  # small tail D20, not <32^2 at 640
                else:
                    cls = index % 4
                    size = 0.02 if index % 3 == 0 else 0.4
                    text = f"{cls} 0.5 0.5 {size} {size}\n"
                    if index % 5 == 0:
                        text += f"{(cls + 1) % 4} 0.3 0.3 0.15 0.15\n"
                label.write_text(text, encoding="utf-8")
                boxes = parse_boxes(text)
                counts = {c: sum(b["class"] == c for b in boxes) for c in CLASSES}
                source = f"{country}/train/images/SYNTHETIC_{index}.png"
                records.append({"country": country, "split": split, "group_id": f"SYNTHETIC_{country}_{index}",
                                "category": "target_only" if boxes else "empty_xml", "source_image": source,
                                "image_path": image_path, "label_path": label_path,
                                "image_sha256": sha(image), "label_sha256": sha(label), **counts})
                raw_rows.append({"image_path": source, "width": 64, "height": 64})
        write_csv(inventory / "manifest.csv", tuple(raw_rows[0]), raw_rows)
        for split in ("val_id", "test_ood"):
            subset = [r for r in records if r["split"] == split]
            write_csv(inventory / f"{split}.csv", tuple(subset[0]), subset)
        root = self.repo / "reports/domain_shift"
        root.mkdir(parents=True)
        for name in REPORT_2_7A:
            (root / name).write_text("SYNTHETIC prior 2.7A report\n", encoding="utf-8")
        checkpoint = self.repo / CHECKPOINT
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"SYNTHETIC NOT A MODEL")
        for split in ("test_id", "test_ood"):
            path = self.repo / f"artifacts/SYNTHETIC_evaluations/B2_{split}/metrics_summary.json"
            path.parent.mkdir(parents=True)
            write_json(path, {"model": "B2", "split": split, "checkpoint_sha256": sha(checkpoint)})

    def prepare(self, output=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(self.repo, output or self.output, seed=42)

    def snapshot(self):
        return {p: sha(p) for p in self.repo.rglob("*") if p.is_file() and not p.is_relative_to(self.output)}

    def test_sample_is_reproducible_with_seed_and_input_reordering(self):
        self.fixtures()
        candidates, _, _, _ = load_candidates(self.repo)
        first, _ = select_sample(candidates, 42)
        second, _ = select_sample(list(reversed(candidates)), 42)
        self.assertEqual([r["image_path"] for r in first], [r["image_path"] for r in second])
        self.assertEqual(len(first), 32)
        self.assertEqual(len({r["image_path"] for r in first}), 32)

    def test_quotas_classes_size_negatives_and_original_splits(self):
        self.fixtures()
        candidates, _, _, _ = load_candidates(self.repo)
        rows, warnings = select_sample(candidates)
        for country, count in (("India", 8), ("Japan", 8), ("Czech", 16)):
            subset = [r for r in rows if r["country"] == country]
            self.assertEqual(len(subset), count)
            self.assertEqual({b["class"] for r in subset for b in r["boxes"]}, set(CLASSES))
            self.assertTrue(any("no_target" in r["flags"] for r in subset))
            self.assertTrue(any("multiple_objects" in r["flags"] for r in subset))
            self.assertTrue(all(r["split"] == ("test_ood" if country == "Czech" else "val_id") for r in subset))
        self.assertEqual(warnings, [])

    def test_absent_absolute_small_d20_is_explicit_fallback_not_fabricated(self):
        self.fixtures()
        candidates, _, _, threshold = load_candidates(self.repo)
        self.assertIsNotNone(threshold)
        self.assertFalse(any("D20_small640" in r["flags"] for r in candidates if r["country"] == "Czech"))
        rows, _ = select_sample(candidates)
        subset = [r for r in rows if r["requested_stratum"] == "D20_small640"]
        self.assertEqual(len(subset), 2)
        self.assertTrue(all(r["selected_stratum"] == "D20_lower_quartile" and r["selection_note"] for r in subset))

    def test_small_pool_adapts_without_duplicate_images(self):
        box = {"class": "D00", "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2}
        candidates = [{"country": "India", "image_path": "SYNTHETIC/one.png", "group_id": "one", "boxes": [box]}]
        annotate_features(candidates)
        selected, warnings = select_sample(candidates)
        self.assertEqual(len(selected), 1)
        self.assertTrue(warnings)

    def test_missing_or_corrupt_label_is_excluded_not_a_negative(self):
        self.fixtures()
        row = read_csv(self.repo / "reports/data_preparation/val_id.csv")[1]
        path = self.data / row["label_path"]
        path.write_text("SYNTHETIC corrupt")
        candidates, resources, issues, _ = load_candidates(self.repo)
        self.assertEqual(len(issues), 1)
        self.assertFalse(any(r["image_path"] == row["image_path"] for r in candidates))
        self.assertEqual(resources["India"]["eligible"], 23)
        # Renaming only this synthetic temporary label simulates a missing source.
        path.rename(path.with_suffix(".SYNTHETIC_missing"))
        _, _, issues, _ = load_candidates(self.repo)
        self.assertEqual(issues[0]["reason"], "missing_label")

    def test_normalized_box_to_pixels_and_overlay_preserve_original(self):
        box = {"class": "D00", "x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5}
        self.assertEqual(pixel_box(box, 64, 64), (16, 16, 48, 48))
        with Image.new("RGB", (64, 64), "#646464") as source:
            before = source.tobytes()
            original, gt = thumbnail_pair(source, [box], (64, 64))
            self.assertEqual(source.tobytes(), before)
            self.assertEqual(original.tobytes(), before)
            self.assertEqual(gt.getpixel((16, 40)), ImageColor.getrgb(COLORS["D00"]))
            self.assertEqual(original.getpixel((16, 40)), (100, 100, 100))
            original.close()
            gt.close()

    def test_tiny_boxes_at_raster_edge_do_not_fail_or_change_annotations(self):
        box = {"class": "D40", "x": 0.9995, "y": 0.9995, "w": 0.001, "h": 0.001}
        before = dict(box)
        with Image.new("RGB", (100, 100), "gray") as source:
            original, gt = thumbnail_pair(source, [box], (32, 32))
            self.assertEqual(box, before)
            self.assertEqual(original.size, gt.size)
            original.close()
            gt.close()

    def test_invalid_yolo_data_is_rejected(self):
        for text in ("4 .5 .5 .2 .2", "0 nan .5 .2 .2", "0 .99 .5 .2 .2", "0 .5 .5 0 .2"):
            with self.assertRaises(ValueError):
                parse_boxes(text)
        self.assertEqual(parse_boxes(""), [])

    def test_sources_checkpoint_and_2_7a_reports_unchanged_after_rendering(self):
        self.fixtures()
        before = self.snapshot()
        result = self.prepare()
        self.assertEqual(before, {p: sha(p) for p in before})
        self.assertFalse(result["inference_executed"])
        self.assertEqual(result["selected_images"], 32)
        self.assertEqual(result["unavailable_resources"], 0)
        self.assertTrue(result["checkpoint"]["present"])
        self.assertEqual({p.name for p in self.output.iterdir()}, {"sample_manifest.csv", "visual_review_ID.png", "visual_review_Czech.png", "visual_review_2_7B1.md"})
        for name in ("visual_review_ID.png", "visual_review_Czech.png"):
            with Image.open(self.output / name) as sheet:
                sheet.load()
                self.assertGreater(sheet.width, 2000)
        manifest = read_csv(self.output / "sample_manifest.csv")
        self.assertTrue(all("error_type" not in row for row in manifest))

    def test_deterministic_pngs_and_refusal_to_overwrite(self):
        self.fixtures()
        self.prepare()
        second = self.repo / "reports/domain_shift/review_second"
        self.prepare(second)
        for path in self.output.iterdir():
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes(), path.name)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.prepare()

    def test_selected_corrupt_image_is_detected_before_drawing(self):
        self.fixtures()
        candidates, _, _, _ = load_candidates(self.repo)
        chosen, _ = select_sample(candidates)
        (self.data / chosen[0]["image_path"]).write_bytes(b"SYNTHETIC not an image")
        with self.assertRaisesRegex(ValueError, "image SHA"):
            self.prepare()

    def test_archive_predictions_are_listed_as_candidates_not_inferred_from_plots(self):
        self.fixtures()
        path = self.repo / "artifacts/SYNTHETIC_B2_final_evaluations.zip"
        with zipfile.ZipFile(path, "x") as archive:
            archive.writestr("B2_test_ood/metrics_summary.json", "{}")
            archive.writestr("B2_test_ood/predictions.jsonl", "SYNTHETIC not real predictions")
            archive.writestr("B2_test_ood/confusion_matrix.png", "SYNTHETIC not an image")
        numeric, mosaics, archives = prediction_resources(self.repo)
        self.assertEqual(numeric, [])
        self.assertEqual(mosaics, [])
        self.assertEqual(archives[0]["other_numeric_candidates"], ["B2_test_ood/predictions.jsonl"])
        self.assertEqual(archives[0]["metric_summaries"], ["B2_test_ood/metrics_summary.json"])


if __name__ == "__main__":
    unittest.main()
