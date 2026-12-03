"""SYNTHETIC images/XML only; no real RDD2022 data or historical reports used."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src.data import audit, build_manifest


HISTORICAL = ["India", "Japan", "Czech"]
ALL_COUNTRIES = HISTORICAL + ["China_MotorBike"]


class CountryScopeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name) / "SYNTHETIC path with spaces"
        self.root = self.base / "raw" / "RDD2022"
        for country in ALL_COUNTRIES:
            self.fixture(country)

    def fixture(self, country):
        folder = self.root / country / "train"
        image = folder / "images" / "SYNTHETIC.png"
        xml = folder / "annotations" / "xmls" / "SYNTHETIC.xml"
        image.parent.mkdir(parents=True, exist_ok=True)
        xml.parent.mkdir(parents=True, exist_ok=True)
        with Image.new("RGB", (24, 16), "gray") as pixels:
            pixels.save(image)
        labels = ("D10", "Repair") if country == "China_MotorBike" else ("D00",)
        objects = "".join(f"<object><name>{label}</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
                          "<xmax>12</xmax><ymax>8</ymax></bndbox></object>" for label in labels)
        xml.write_text("<annotation><filename>SYNTHETIC.png</filename><size><width>24</width>"
                       f"<height>16</height></size>{objects}</annotation>", encoding="utf-8")

    def invoke(self, module, countries=None, name="SYNTHETIC_output", input_path=None):
        output = self.base / name
        args = ["--input", str(input_path or self.root), "--output", str(output)]
        if countries is not None:
            args.extend(["--countries", *countries])
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            result = module.main(args)
        return result, output, log.getvalue()

    def snapshot(self):
        return {p.relative_to(self.base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.base.rglob("*") if p.is_file()}

    def test_historical_selection_uses_only_three_explicit_country_roots(self):
        roots, countries = audit.resolve_country_scope([self.root], HISTORICAL)
        self.assertEqual(set(roots), {self.root.resolve() / c for c in HISTORICAL})
        self.assertEqual(countries, sorted(HISTORICAL))
        roots2, _ = audit.resolve_country_scope([self.root, self.root / "India"], ["india", "India"])
        self.assertEqual(roots2, [self.root.resolve() / "India"])

    def test_direct_country_inputs_and_global_selection_are_supported(self):
        roots, countries = audit.resolve_country_scope([self.root / "China_MotorBike"], ["China_MotorBike"])
        self.assertEqual(roots, [self.root.resolve() / "China_MotorBike"])
        self.assertEqual(countries, ["China_MotorBike"])
        self.assertEqual(audit.resolve_country_scope([self.root]), audit.resolve_country_scope([self.root], ["all"]))

    def test_invalid_absent_and_mixed_all_selection_fail_clearly(self):
        for names, inputs, message in [
            (["SYNTHETIC_INVALID"], [self.root], "Unknown countries"),
            (["Japan"], [self.root / "India"], "Country directory not found"),
            (["all", "India"], [self.root], "all alone"),
            ([], [self.root], "non-empty"),
        ]:
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, message):
                audit.resolve_country_scope(inputs, names)

    def test_ambiguous_country_across_roots_is_rejected(self):
        other = self.base / "SYNTHETIC_other_dataset"
        (other / "India").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous country"):
            audit.resolve_country_scope([self.root, other], ["India"])

    def test_country_alias_escaping_input_is_rejected(self):
        # SYNTHETIC directory listing emulates a link without Windows symlink privileges.
        external = self.base / "SYNTHETIC_external" / "India"
        external.mkdir(parents=True)
        with patch.object(Path, "iterdir", return_value=iter([external])):
            with self.assertRaisesRegex(ValueError, "escapes input root"):
                audit.resolve_country_scope([self.root], ["India"])

    def test_audit_cli_historical_scope_excludes_china(self):
        result, output, log = self.invoke(audit, HISTORICAL)
        report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["xml_count"], 3)
        self.assertEqual(set(report["countries"]), set(HISTORICAL))
        self.assertEqual(report["data_scope"], {"mode": "selected", "countries": sorted(HISTORICAL)})
        self.assertIn("Country scope:", log)

    def test_audit_cli_china_alone_preserves_unknown_repair_annotations(self):
        result, output, _ = self.invoke(audit, ["China_MotorBike"])
        report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(report["image_count"], 1)
        self.assertEqual(set(report["countries"]), {"China_MotorBike"})
        self.assertEqual(report["instances_per_class"]["D10"], 1)
        self.assertEqual(report["unknown_class_counts"], {"Repair": 1})

    def test_global_cli_legacy_and_explicit_all_include_every_folder(self):
        self.fixture("SYNTHETIC_OTHER")
        for module in (audit, build_manifest):
            for index, countries in enumerate((None, ["all"])):
                with self.subTest(module=module.__name__, countries=countries):
                    result, output, log = self.invoke(module, countries, f"SYNTHETIC_{module.__name__}_{index}")
                    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(result, 0)
                    self.assertEqual(report["image_count"], 5)
                    self.assertEqual(report["data_scope"], {"mode": "all", "countries": None})
                    self.assertIn("unassigned", report["countries"])
                    self.assertIn("ALL input folders", log)
                    if countries is None:
                        self.assertIn("WARNING: no country filter", log)

    def test_manifest_historical_rows_keep_original_relative_paths_and_values(self):
        all_rows, _ = build_manifest.collect_manifest(self.root)
        rows, summary = build_manifest.collect_manifest(self.root, countries=HISTORICAL)
        self.assertEqual(rows, [r for r in all_rows if r["country"] in HISTORICAL])
        self.assertEqual(summary["image_count"], 3)
        for row in rows:
            self.assertEqual(row["image_path"], f"{row['country']}/train/images/SYNTHETIC.png")
            self.assertEqual(row["xml_path"], f"{row['country']}/train/annotations/xmls/SYNTHETIC.xml")
        result, output, _ = self.invoke(build_manifest, HISTORICAL)
        self.assertEqual(result, 0)
        self.assertEqual(json.loads((output / "summary.json").read_text())["data_scope"]["countries"], sorted(HISTORICAL))

    def test_manifest_china_alone_does_not_assign_training_role_or_drop_repair(self):
        result, output, _ = self.invoke(build_manifest, ["China_MotorBike"])
        self.assertEqual(result, 0)
        report = json.loads((output / "summary.json").read_text())
        self.assertEqual(list(report["countries"]), ["China_MotorBike"])
        rows, _ = build_manifest.collect_manifest(self.root, countries=["China_MotorBike"])
        self.assertEqual(rows[0]["domain_role"], "unassigned")
        self.assertEqual(rows[0]["category"], "mixed")
        self.assertEqual(rows[0]["non_target_count"], 1)

    def test_legacy_python_apis_and_generic_input_layout_stay_compatible(self):
        rows, summary = build_manifest.collect_manifest(self.root)
        self.assertEqual((rows, summary), build_manifest.collect_manifest(self.root, countries=["all"]))
        self.assertEqual(audit.audit([self.root])["image_count"], 4)
        generic = self.root / "India" / "train"
        self.assertEqual(len(build_manifest.collect_manifest(generic)[0]), 1)

    def test_bad_cli_country_does_not_start_processing_or_create_reports(self):
        for module in (audit, build_manifest):
            processor = "audit" if module is audit else "collect_manifest"
            for names in (["SYNTHETIC_INVALID"], ["Japan"], ["all", "India"]):
                with self.subTest(module=module.__name__, names=names):
                    with patch.object(module, processor, side_effect=AssertionError("must not process")):
                        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                            self.invoke(module, names, "SYNTHETIC_invalid_output", self.root / "India")
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse((self.base / "SYNTHETIC_invalid_output").exists())

    def test_selected_runs_preserve_sources_and_refuse_existing_historical_output(self):
        historical = self.base / "SYNTHETIC_frozen_reports"
        historical.mkdir()
        (historical / "summary.json").write_text('{"SYNTHETIC_frozen": true}', encoding="utf-8")
        before = self.snapshot()
        for module in (audit, build_manifest):
            with self.subTest(module=module.__name__):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    self.invoke(module, HISTORICAL, historical.name)
                self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.snapshot(), before)
        for module in (audit, build_manifest):
            self.invoke(module, HISTORICAL, f"SYNTHETIC_new_{module.__name__}")
        after = self.snapshot()
        self.assertTrue(all(after[path] == digest for path, digest in before.items()))

    def test_output_inside_raw_sibling_is_rejected(self):
        for module in (audit, build_manifest):
            with self.subTest(module=module.__name__):
                output = self.root / "Japan" / "SYNTHETIC_forbidden_output"
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.invoke(module, ["India"], str(output), self.root / "India")
                self.assertFalse(output.exists())

    def test_unselected_country_is_never_opened(self):
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if "China_MotorBike" in path.parts:
                raise AssertionError("An unselected country was opened")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", new=guarded_open):
            self.invoke(audit, HISTORICAL, "SYNTHETIC_audit_unselected")
            self.invoke(build_manifest, HISTORICAL, "SYNTHETIC_manifest_unselected")


if __name__ == "__main__":
    unittest.main()
