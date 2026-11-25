"""SYNTHETIC fixtures only: no real predictions, checkpoints or model imports."""

from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from src.analysis import infer_visual_review as common
from src.analysis.analyze_visual_errors import analyze, iou, load_predictions, match, overlay, COLORS
from src.analysis.prepare_visual_inference import build, PREFIX, RUNTIMES
from src.analysis.visual_review import CHECKPOINT


def box(index=0, cls=0, xy=(10, 10, 30, 30), score=None):
    value = {"index": index, "class_id": cls, "xyxy": list(xy)}
    if score is not None:
        value["score"] = score
    return value


class MatchingTests(unittest.TestCase):
    def test_continuous_iou_no_plus_one(self):
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1/3)
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1)

    def test_one_to_one_score_order_and_duplicate_fp(self):
        result = match([box()], [box(0, score=.6), box(1, score=.9)])
        self.assertEqual([r["status"] for r in result], ["TP", "FP"])
        self.assertEqual(result[0]["prediction"]["index"], 1)
        self.assertEqual(result[1]["possible_explanation"], "competing_duplicate_candidate")

    def test_ties_are_by_prediction_and_gt_indices(self):
        gt = [box(3), box(1)]
        preds = [box(4, score=.8), box(2, score=.8)]
        a, b = match(gt, preds), match(list(reversed(gt)), list(reversed(preds)))
        self.assertEqual(a, b)
        self.assertEqual([(r["prediction"]["index"], r["gt"]["index"]) for r in a], [(2, 1), (4, 3)])

    def test_fixed_confidence_boundary(self):
        self.assertEqual(match([box()], [box(score=.25)])[0]["status"], "TP")
        low = match([box()], [box(score=.249999)])
        self.assertEqual([r["status"] for r in low], ["FN"])
        self.assertEqual(low[0]["possible_explanation"], "below_fixed_diagnostic_confidence")

    def test_iou_boundary_is_inclusive(self):
        self.assertEqual(match([box(xy=(0, 0, 10, 10))], [box(xy=(0, 0, 5, 10), score=.9)])[0]["status"], "TP")

    def test_wrong_class_yields_fp_and_fn_not_tp(self):
        result = match([box(cls=0)], [box(cls=1, score=.8)])
        self.assertEqual(Counter(r["status"] for r in result), {"FP": 1, "FN": 1})
        self.assertTrue(all(r["possible_explanation"] == "class_confusion_candidate" for r in result))

    def test_localization_candidate_does_not_change_counts(self):
        result = match([box(xy=(0, 0, 10, 10))], [box(xy=(5, 0, 15, 10), score=.8)])
        self.assertEqual([r["status"] for r in result], ["FP", "FN"])
        self.assertTrue(all(r["possible_explanation"] == "localization_candidate" for r in result))

    def test_empty_labels_and_no_predictions(self):
        self.assertEqual(common.ground_truth("", 100, 80), [])
        self.assertEqual(match([], []), [])
        self.assertEqual(match([], [box(score=.8)])[0]["status"], "FP")
        self.assertEqual(match([box()], [])[0]["status"], "FN")

    def test_drawing_colors_and_input_preservation(self):
        with Image.new("RGB", (100, 100), "gray") as source:
            before = source.tobytes()
            for status, color in COLORS.items():
                result = overlay(source, [(status, box(xy=(20, 35, 80, 85)))], (100, 100))
                self.assertEqual(result.getpixel((20, 60)), tuple(bytes.fromhex(color[1:])))
                self.assertEqual(source.tobytes(), before)
                result.close()


class PortablePackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B2_visual_")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.data = self.repo / "data/processed/roadguard_v1"
        self.review = self.repo / "reports/domain_shift/visual_review"
        self.review.mkdir(parents=True)
        for name in ("diagnostic_2_7A.md", "country_comparison.csv", "class_gap.csv", "missing_evidence.md"):
            (self.review.parent / name).write_text("SYNTHETIC previous report", encoding="utf-8")
        self.rows = []
        for country, count in common.COUNTS.items():
            for i in range(count):
                folder = "test_ood" if country == "Czech" else "val"
                stem = f"SYNTHETIC_{country}_{i:02}"
                image = self.data / f"images/{folder}/{stem}.png"
                label = self.data / f"labels/{folder}/{stem}.txt"
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                with Image.new("RGB", (100, 80), (i*10, 90, 80)) as im:
                    im.save(image)
                label.write_text("" if i == 0 else f"{i%4} .5 .5 .2 .25\n", encoding="utf-8")
                self.rows.append(dict(sample_id=stem, panel="Czech" if country == "Czech" else "ID", country=country,
                                      split="test_ood" if country == "Czech" else "val_id", width=100, height=80,
                                      image_path=image.relative_to(self.data).as_posix(), label_path=label.relative_to(self.data).as_posix(),
                                      image_sha256=common.sha(image), label_sha256=common.sha(label), target_objects=int(i != 0),
                                      **{c: int(i != 0 and j == i%4) for j, c in enumerate(common.CLASSES)}))
        self.manifest = self.review / "sample_manifest.csv"
        common.write_csv(self.manifest, tuple(self.rows[0]), self.rows)
        self.checkpoint = self.repo / CHECKPOINT
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"SYNTHETIC fake checkpoint, never a model")
        for name, value in (("B2_SHA", common.sha(self.checkpoint)), ("MANIFEST_SHA", common.sha(self.manifest))):
            patcher = patch.object(common, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        scripts = self.repo / "src/analysis"
        scripts.mkdir(parents=True)
        for name in RUNTIMES:
            shutil.copyfile(Path(common.__file__).parent / name, scripts / name)
        self.destination = self.repo / "artifacts/SYNTHETIC_visual_package"
        self.summary = build(self.repo, self.destination, self.review / "inference_protocol_2_7B2.md")
        self.package = self.destination / PREFIX

    def export_synthetic(self):
        folder = self.repo / "SYNTHETIC_predictions"
        folder.mkdir()
        records, counts = [], {}
        for row in common.verify_package(self.package):
            gt = common.ground_truth(common.safe_path(self.package, row["label_path"]).read_text(), 100, 80)
            detections = [[*g["xyxy"], .8, g["class_id"]] for g in gt]
            records.extend(common.export_result(row, detections))
            counts[row["sample_id"]] = len(detections)
        predictions = folder / "predictions_B2_32.csv"
        common.write_csv(predictions, common.PRED_FIELDS, records)
        common.write_json(folder / "inference_run.json", {
            "schema": "roadguard_2_7B2_run_v1", "complete": True, "protocol": common.protocol(),
            "checkpoint_sha256": common.B2_SHA, "manifest_sha256": common.MANIFEST_SHA,
            "protocol_sha256": common.sha(self.package / "protocol.json"), "predictions_sha256": common.sha(predictions),
            "inference_script_sha256": common.sha(common.__file__), "versions": {"ultralytics": common.VERSION},
            "predictor_args": common.OPTIONS, "per_image_detections": counts, "max_det_reached": [],
            "SYNTHETIC": "Test fixture only, never real inference"})
        return predictions

    def test_exact_package_and_independent_copies_preserve_inputs(self):
        self.assertEqual(len(common.verify_package(self.package, self.destination / "B2_best.pt")), 32)
        self.assertEqual((self.package / "sample_manifest.csv").read_bytes(), self.manifest.read_bytes())
        self.assertEqual(common.sha(self.checkpoint), common.B2_SHA)
        self.assertFalse(self.summary["inference_executed"])
        with zipfile.ZipFile(self.summary["zip_path"]) as z:
            self.assertEqual(len(z.namelist()), 67)
            self.assertFalse(any(name.endswith(".pt") or "/train/" in name or "/test_id/" in name for name in z.namelist()))
        for row in self.rows:
            for key in ("image", "label"):
                self.assertEqual(common.sha(self.data / row[key+"_path"]), row[key+"_sha256"])
                self.assertNotEqual((self.data / row[key+"_path"]).stat().st_ino, (self.package / row[key+"_path"]).stat().st_ino)

    def test_protocol_changes_are_rejected(self):
        path = self.package / "protocol.json"
        value = json.loads(path.read_text())
        value["diagnostic_confidence"] = .3
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            common.verify_package(self.package)

    def test_mutated_image_missing_label_wrong_weights_are_rejected(self):
        wrong = self.destination / "wrong.pt"
        wrong.write_bytes(self.checkpoint.read_bytes())
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            common.verify_package(self.package, wrong)
        path = self.package / self.rows[0]["image_path"]
        path.write_bytes(b"SYNTHETIC corrupt")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            common.verify_package(self.package)

    def test_explicit_empty_prediction_and_incomplete_export(self):
        predictions = self.export_synthetic()
        rows = common.verify_package(self.package)
        parsed, _ = load_predictions(self.package, predictions, rows)
        self.assertEqual(sum(not p for p in parsed.values()), 3)
        records = common.read_csv(predictions)
        predictions.write_text("", encoding="utf-8")
        with predictions.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=common.PRED_FIELDS)
            writer.writeheader()
            writer.writerows(records[1:])
        run_path = predictions.parent / "inference_run.json"
        run = json.loads(run_path.read_text())
        run["predictions_sha256"] = common.sha(predictions)
        run_path.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "omitted"):
            load_predictions(self.package, predictions, rows)

    def test_invalid_prediction_values_and_labels(self):
        for values in ([0, 0, 10, 10, .8, 4], [0, 0, 10, 10, float('nan'), 0], [0, 0, 101, 10, .8, 0]):
            with self.assertRaises(ValueError):
                common.export_result(self.rows[0], [values])
        for text in ("4 .5 .5 .2 .2", "0 nan .5 .2 .2", "0 .99 .5 .2 .2"):
            with self.assertRaises(ValueError):
                common.ground_truth(text, 100, 80)

    def test_synthetic_end_to_end_analysis_and_source_preservation(self):
        predictions = self.export_synthetic()
        before = {p: common.sha(p) for p in self.package.rglob("*") if p.is_file()}
        output = self.repo / "SYNTHETIC_error_outputs"
        result = analyze(self.package, predictions, output)
        self.assertEqual((result["TP"], result["FP"], result["FN"]), (29, 0, 0))
        self.assertEqual(len(common.read_csv(output / "error_summary_32.csv")), 12)
        self.assertEqual({p.name for p in output.iterdir()}, {"errors_B2_32.csv", "error_summary_32.csv", "visual_errors_ID.png", "visual_errors_Czech.png", "diagnostic_2_7B2.md"})
        for name in ("visual_errors_ID.png", "visual_errors_Czech.png"):
            with Image.open(output / name) as im:
                im.load()
                self.assertGreater(im.width, 2000)
        self.assertEqual(before, {p: common.sha(p) for p in before})
        with self.assertRaisesRegex(ValueError, "already exists"):
            analyze(self.package, predictions, output)

    def test_refuse_inference_without_approval_or_outside_kaggle(self):
        for approved in (False, True):
            with self.assertRaises(ValueError):
                common.infer(self.package, self.destination / "B2_best.pt", self.repo / "never_created", approved)
        self.assertFalse((self.repo / "never_created").exists())


if __name__ == "__main__":
    unittest.main()
