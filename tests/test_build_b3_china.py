"""SYNTHETIC fixtures only; no real model/checkpoint load or inference."""

from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from src.data import build_b3_china as b3
from src.data.build_b2_fulltrain import REQUIRED_ARGS


def photo(seed):
    rng=random.Random(seed)
    with Image.new("RGB",(64,48)) as im:
        im.putdata([(rng.randrange(256),rng.randrange(256),rng.randrange(256)) for _ in range(64*48)])
        stream=BytesIO();im.save(stream,format="JPEG")
        return stream.getvalue()


def xml(name, classes):
    root=ET.Element("annotation")
    ET.SubElement(root,"filename").text=name
    size=ET.SubElement(root,"size")
    ET.SubElement(size,"width").text="64";ET.SubElement(size,"height").text="48"
    for cls in classes:
        obj=ET.SubElement(root,"object");ET.SubElement(obj,"name").text=cls
        box=ET.SubElement(obj,"bndbox")
        for key,value in zip(("xmin","ymin","xmax","ymax"),(4,6,28,30)):
            ET.SubElement(box,key).text=str(value)
    return ET.tostring(root)


def similarity_row(path, country, value, retained=True, digest=None):
    return {"image_path":path,"xml_path":path+".xml","country":country,"dhash64":f"{value:016x}",
            "sha256":digest or path,"retained":retained}


class B3RepairTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="SYNTHETIC_B3_")
        self.addCleanup(temp.cleanup);self.repo=Path(temp.name)
        self.archive=self.repo/"SYNTHETIC_China_MotorBike.zip"
        with zipfile.ZipFile(self.archive,"x") as z:
            for i,classes in enumerate((["D00"],["D10"],["D20"],["D40"],["Repair","D20"],["Repair"])):
                name=f"SYNTHETIC_China_{i}.jpg"
                z.writestr("China_MotorBike/train/images/"+name,photo(i+1))
                z.writestr("China_MotorBike/train/annotations/xmls/"+name.replace('.jpg','.xml'),xml(name,classes))
            z.writestr("China_MotorBike/test/images/SYNTHETIC_test.jpg",b"SYNTHETIC test deliberately not decoded")
        p=patch.object(b3,"ARCHIVE_SHA",b3.sha(self.archive));p.start();self.addCleanup(p.stop)

    def test_repair_excludes_whole_mixed_and_only_images_before_conversion(self):
        original=b3.convert_annotation
        def checked(content,*args):
            self.assertNotIn(b"Repair",content)
            return original(content,*args)
        before=b3.sha(self.archive)
        with patch.object(b3,"convert_annotation",side_effect=checked) as converter:
            rows=b3.scan_china(self.archive)
        self.assertEqual(converter.call_count,4)
        self.assertEqual(len(rows),6)
        kept=[r for r in rows if r["retained"]]
        removed=[r for r in rows if not r["retained"]]
        self.assertEqual(Counter(r["category"] for r in removed),{"mixed":1,"non_target_only":1})
        self.assertTrue(all(not r["label_text"] for r in removed))
        self.assertTrue(all(sum(b3.label_counts(r["label_text"]).values()) == 1 for r in kept))
        self.assertEqual(before,b3.sha(self.archive))

    def test_mapping_and_exact_normalization_no_plus_one(self):
        rows=[r for r in b3.scan_china(self.archive) if r["retained"]]
        for i,row in enumerate(rows):
            tokens=row["label_text"].split()
            self.assertEqual(int(tokens[0]),i)
            self.assertEqual(list(map(float,tokens[1:])),[.25,.375,.375,.5])

    def test_box_stats_exclude_all_targets_in_repair_images(self):
        rows=b3.scan_china(self.archive)
        stats=b3.box_statistics(rows)
        self.assertEqual({c:v["relative_area"]["count"] for c,v in stats.items()},dict.fromkeys(b3.CLASSES,1))
        self.assertEqual(sum(r["D20"] for r in rows if not r["retained"]),1)

    def test_protected_overlap_through_excluded_repair_bridge_is_rejected(self):
        ids=[similarity_row("India/train/images/id.jpg","India",0)]
        china=[similarity_row("China_MotorBike/train/images/excluded.jpg","China_MotorBike",15,False),
               similarity_row("China_MotorBike/train/images/retained.jpg","China_MotorBike",255,True)]
        protected=[{"source_image":ids[0]["image_path"],"split":"val_id","image_sha256":ids[0]["sha256"]}]
        b3.anti_leak(ids,[china[1]],protected)
        with self.assertRaisesRegex(ValueError,"protected"):
            b3.anti_leak(ids,china,protected)

    def test_exact_test_identity_and_Czech_reference_rejected(self):
        ids=[similarity_row("Japan/train/images/id.jpg","Japan",0)]
        china=[similarity_row("China_MotorBike/train/images/c.jpg","China_MotorBike",2**64-1,digest=ids[0]["sha256"])]
        protected=[{"source_image":ids[0]["image_path"],"split":"test_id","image_sha256":ids[0]["sha256"]}]
        with self.assertRaises(ValueError):b3.anti_leak(ids,china,protected)
        ids[0]["country"]="Czech"
        with self.assertRaisesRegex(ValueError,"exclude Czech"):b3.anti_leak(ids,china,protected)

    def test_removed_bridge_group_is_preserved_without_deleting_retained_images(self):
        china=[similarity_row("a","China_MotorBike",0,True),similarity_row("b","China_MotorBike",15,False),
               similarity_row("c","China_MotorBike",255,True)]
        membership,summary,_=b3.anti_leak([],china,[])
        self.assertEqual(membership['a'],membership['c'])
        self.assertEqual(summary['retained_China_groups'],1)
        self.assertEqual(summary['retained_China_direct_pairs'],0)
        self.assertEqual(summary['largest_retained_China_group'],2)

    def test_initial_asset_URL_is_not_a_binary_identity(self):
        notebook=self.repo/'SYNTHETIC_B2.ipynb'
        b3.write_json(notebook,{"cells":[{"outputs":[{"text":["Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"]}]}]})
        evidence=b3.initialization_evidence(notebook)
        self.assertEqual(len(evidence['observed_asset_urls']),1)
        self.assertFalse(evidence['binary_identity_verified'])
        self.assertIsNone(evidence['initial_sha256'])
        self.assertTrue(evidence['training_blocked'])

    def test_full_synthetic_candidate_preserves_ID_and_contains_no_test(self):
        inventory=self.repo/'reports/data_preparation';inventory.mkdir(parents=True)
        source=self.repo/'data/processed/SYNTHETIC_B2';source.mkdir(parents=True)
        old=self.repo/'reports/b0_5k';old.mkdir();(old/'summary.json').write_text('{}')
        base=[];ids=[];splits=[]
        for i,(country,split,cls) in enumerate((('India','train_id',0),('Japan','val_id',1),('Japan','test_id',2))):
            folder={'train_id':'train','val_id':'val','test_id':'test_id'}[split]
            name=f'SYNTHETIC_{country}_{i}.jpg';content=photo(100+i)
            with Image.open(BytesIO(content)) as im: dh=f'{b3.dhash(im):016x}'
            source_image=f'{country}/train/images/{name}'
            row=dict(split=split,group_id=f'SYNTHETIC_group_{i}',country=country,category='target_only',source_image=source_image,
                     source_xml=source_image.replace('images/','annotations/xmls/').replace('.jpg','.xml'),image_path=f'images/{folder}/{name}',
                     label_path=f'labels/{folder}/{name.replace(".jpg",".txt")}',image_sha256=__import__('hashlib').sha256(content).hexdigest(),
                     xml_sha256='SYNTHETIC xml hash',label_sha256='',**{c:str(int(j==cls)) for j,c in enumerate(b3.CLASSES)},empty_label='False',original_empty_xml='False')
            text=f'{cls} .5 .5 .2 .2\n'
            row['label_sha256']=__import__('hashlib').sha256(text.encode()).hexdigest()
            splits.append(row)
            ids.append(dict(country=country,image_path=source_image,xml_path=row['source_xml'],sha256=row['image_sha256'],dhash64=dh,width='64',height='48'))
            if split!='test_id':
                for key,data in (('image_path',content),('label_path',text.encode())):
                    p=source/row[key];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
                base.append(row)
        b3.write_csv(source/'manifest.csv',tuple(base[0]),base)
        b3.write_csv(inventory/'manifest.csv',tuple(ids[0]),ids)
        b3.write_json(inventory/'yolo_preparation_summary.json',{'input_sha256':{'manifest.csv':b3.sha(inventory/'manifest.csv')}})
        b3.write_csv(inventory/'split_manifest.csv',tuple(splits[0]),splits)
        for split in ('train_id','val_id','test_id'):
            b3.write_csv(inventory/f'{split}.csv',tuple(splits[0]),[r for r in splits if r['split']==split])
        args=self.repo/'artifacts/roadguard_B2_fulltrain_artifacts/args.yaml';args.parent.mkdir(parents=True)
        args.write_text('\n'.join(f'{k}: {json.dumps(v)}' for k,v in REQUIRED_ARGS.items())+'\n')
        weights=args.parent/'weights/best.pt';weights.parent.mkdir();weights.write_bytes(b'SYNTHETIC trained checkpoint, never loaded')
        output=self.repo/'data/processed/SYNTHETIC_B3';reports=self.repo/'reports/SYNTHETIC_B3'
        expected={'source_images':6,'repair_images':2,'repair_instances':2,'retained_images':4,'retained_instances':dict.fromkeys(b3.CLASSES,1)}
        before={p:b3.sha(p) for p in source.rglob('*') if p.is_file()}
        with patch.object(b3,'load_id_records',return_value=base),patch.object(b3,'EXPECTED_CHINA',expected):
            result=b3.build(self.repo,self.archive,source,inventory,output,reports,self.repo/'SYNTHETIC_missing_notebook.ipynb')
        self.assertEqual(result['splits']['train_id']['images'],5)
        self.assertEqual(result['splits']['val_id']['images'],1)
        self.assertFalse(result['training_authorized'])
        self.assertEqual(len(b3.read_csv(reports/'excluded_Repair_B3.csv')),2)
        self.assertFalse((output/'images/test_id').exists())
        self.assertFalse((output/'images/test_ood').exists())
        self.assertEqual(before,{p:b3.sha(p) for p in before})
        self.assertTrue(b3.validate_existing(output,reports)['ok'])
        with self.assertRaisesRegex(ValueError,'overwrite'):
            b3.build(self.repo,self.archive,source,inventory,output,reports,self.repo/'none')


if __name__=='__main__':unittest.main()
