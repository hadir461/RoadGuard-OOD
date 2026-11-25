"""SYNTHETIC package fixtures only; no model loading or real dataset writes."""

from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from src.data import kaggle_b3_inputs as runtime
from src.data import package_b3_kaggle as pack


class B3PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B3_PACKAGE_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root/"SYNTHETIC_source"
        self.reports = self.root/"SYNTHETIC_reports"
        self.dataset.mkdir(); self.reports.mkdir()
        self.records = []
        for index, (country, split, folder) in enumerate((("India","train_id","train"),
                ("China_MotorBike","train_id","train"), ("Japan","val_id","val"))):
            image = f"images/{folder}/SYNTHETIC_{country}.jpg"
            label = image.replace("images/", "labels/").replace(".jpg", ".txt")
            image_bytes = f"SYNTHETIC image bytes {index}; never decoded by packaging".encode()
            label_bytes = b"0 .5 .5 .2 .2\n"
            for name, content in ((image,image_bytes),(label,label_bytes)):
                path=self.dataset/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(content)
            self.records.append(dict(split=split, country=country, category="target_only", group_id=f"SYNTHETIC_group_{index}",
                source_image=f"{country}/train/images/SYNTHETIC_{index}.jpg", image_path=image, label_path=label,
                image_sha256=hashlib.sha256(image_bytes).hexdigest(),label_sha256=hashlib.sha256(label_bytes).hexdigest(),
                D00="1",D10="0",D20="0",D40="0"))
        with (self.dataset/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(self.records[0]));writer.writeheader();writer.writerows(self.records)
        (self.dataset/"data.yaml").write_text(json.dumps(runtime.CONFIG))
        (self.dataset/"b3_train_args.json").write_text('{"model":"yolo11n.pt","epochs":50}')
        summary={"metadata_sha256":{n:runtime.digest(self.dataset/n) for n in ("manifest.csv","data.yaml","b3_train_args.json")},
                 "source_archive":{"sha256":"SYNTHETIC_archive_SHA"},"anti_leakage":{"protected_ID_component_overlaps":0}}
        (self.reports/"dataset_summary_B3.json").write_text(json.dumps(summary))
        (self.reports/"protocol_B3_China.md").write_text("SYNTHETIC protocol")
        with (self.reports/"excluded_Repair_B3.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["source_image"]);writer.writeheader()
            writer.writerows({"source_image":f"SYNTHETIC_Repair_{i}"} for i in range(223))
        self.weight=b"SYNTHETIC pretrained, never loaded"
        self.weight_sha=hashlib.sha256(self.weight).hexdigest()
        self.bundle=self.root/"SYNTHETIC_bundle.zip"
        with zipfile.ZipFile(self.bundle,"x") as z:
            z.writestr("yolo11n.pt",self.weight)
            z.writestr("provenance.json",json.dumps({"filename":"yolo11n.pt","sha256":self.weight_sha,
                "size_bytes":len(self.weight),"source":"SYNTHETIC_source","historical_B2_byte_identity":"not independently verified"}))
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(runtime,"PRETRAINED_SHA",self.weight_sha))
        stack.enter_context(patch.object(runtime,"COUNTS",{"train_id":2,"val_id":1}))
        stack.enter_context(patch.object(runtime,"COUNTRIES",{"train_id":{"India":1,"China_MotorBike":1},"val_id":{"Japan":1}}))
        self.validator=stack.enter_context(patch.object(pack,"validate_existing",return_value={"ok":True}))

    def build(self, name="SYNTHETIC_output"):
        archive=self.root/name/"SYNTHETIC_dataset.zip"
        result=pack.prepare(self.dataset,self.reports,self.bundle,archive)
        return archive,result

    def test_exact_package_source_preservation_runtime_and_reproducibility(self):
        before={p:runtime.digest(p) for p in self.dataset.rglob("*") if p.is_file()}
        archive,result=self.build()
        self.validator.assert_called_once_with(self.dataset.resolve(),self.reports.resolve())
        self.assertEqual(result["archive_checks"]["entries"],12)
        self.assertEqual(result["archive_checks"]["CRC"],"passed")
        with zipfile.ZipFile(archive) as z:
            self.assertFalse(any(n.endswith(".pt") or "/test" in n or "Czech" in n for n in z.namelist()))
            extracted=self.root/"SYNTHETIC_extracted";z.extractall(extracted)
        root=extracted/runtime.PREFIX
        check=runtime.verify_dataset(root)
        self.assertEqual(check["images"],{"train_id":2,"val_id":1})
        self.assertEqual(before,{p:runtime.digest(p) for p in before})
        other,_=self.build("SYNTHETIC_second_output")
        self.assertEqual(runtime.digest(archive),runtime.digest(other))
        standalone=runpy.run_path(str(root/"verify_inputs.py"))
        standalone["COUNTS"] = runtime.COUNTS
        # Functions keep run_path's own globals; set their test-only cardinalities.
        standalone["verify_dataset"].__globals__.update(COUNTS=runtime.COUNTS,COUNTRIES=runtime.COUNTRIES)
        self.assertEqual(standalone["verify_dataset"](root)["files"],12)

    def test_validation_failure_stops_before_archive(self):
        self.validator.side_effect=ValueError("SYNTHETIC integrity mismatch")
        with self.assertRaisesRegex(ValueError,"integrity mismatch"): self.build()
        self.assertFalse((self.root/"SYNTHETIC_output").exists())

    def test_repair_source_overlap_stops_packaging(self):
        p=self.reports/"excluded_Repair_B3.csv"
        text=p.read_text().replace("SYNTHETIC_Repair_0",self.records[1]["source_image"],1);p.write_text(text)
        with self.assertRaisesRegex(ValueError,"Repair exclusion"): self.build()

    def test_existing_archive_is_not_overwritten(self):
        archive,_=self.build();before=runtime.digest(archive)
        with self.assertRaisesRegex(ValueError,"existing output"): self.build()
        self.assertEqual(before,runtime.digest(archive))

    def test_pretrained_identity_and_name_are_enforced(self):
        p=self.root/"yolo11n.pt";p.write_bytes(self.weight)
        self.assertEqual(runtime.verify_pretrained(p)["sha256"],self.weight_sha)
        p.write_bytes(b"SYNTHETIC changed")
        with self.assertRaises(ValueError):runtime.verify_pretrained(p)
        with patch.object(runtime,"PRETRAINED_SHA","0"*64):
            with self.assertRaisesRegex(ValueError,"Pretrained SHA"):pack.check_bundle(self.bundle)

    def test_zip_dangerous_duplicate_symlink_and_extra_paths(self):
        for name in ("../escape","/absolute","C:/windows","a\\b","a//b",".","a/./b"):
            with self.subTest(name=name),self.assertRaises(ValueError):pack.check_members([zipfile.ZipInfo(name)])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            pack.check_members([zipfile.ZipInfo("a"),zipfile.ZipInfo("A")])
        info=zipfile.ZipInfo("a");info.external_attr=0o120777<<16
        with self.assertRaisesRegex(ValueError,"symbolic"):pack.check_members([info])
        archive=self.root/"SYNTHETIC_bad.zip"
        with zipfile.ZipFile(archive,"x") as z:z.writestr("Czech/test.jpg",b"SYNTHETIC")
        with self.assertRaisesRegex(ValueError,"Unexpected/missing"):pack.verify_archive(archive,{"allowed": "0"*64})

    def test_zip_sha_and_crc_corruption_are_rejected(self):
        archive=self.root/"SYNTHETIC_crc.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:z.writestr("a",b"SYNTHETIC_DATA_1234")
        with self.assertRaisesRegex(ValueError,"SHA mismatch"):pack.verify_archive(archive,{"a":"0"*64})
        content=archive.read_bytes().replace(b"SYNTHETIC_DATA_1234",b"SYNTHETIC_DATA_1235",1);archive.write_bytes(content)
        with self.assertRaisesRegex(ValueError,"CRC failed"):pack.verify_archive(archive,{"a":"0"*64})

    def test_runtime_yaml_is_absolute_and_inputs_and_labels_are_preserved(self):
        dest=self.root/"SYNTHETIC_runtime.yaml"
        runtime.runtime_yaml(self.dataset,dest)
        cfg=json.loads(dest.read_text());self.assertEqual(cfg["path"],self.dataset.resolve().as_posix())
        runtime.runtime_yaml(self.dataset,dest)
        with self.assertRaises(ValueError):runtime.runtime_yaml(self.dataset,self.dataset/"data.yaml")
        dest.write_text("SYNTHETIC different")
        with self.assertRaises(ValueError):runtime.runtime_yaml(self.dataset,dest)
        self.assertEqual(runtime.label_counts("")["D00"],0)
        for text in ("4 .5 .5 .2 .2", "0 nan .5 .2 .2", "0 1 .5 .2 .2"):
            with self.subTest(text=text),self.assertRaises(ValueError):runtime.label_counts(text)


if __name__ == "__main__":
    unittest.main()
