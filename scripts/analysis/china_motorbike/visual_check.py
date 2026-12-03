"""Deterministic train-only GT contact sheet. No predictions or label edits."""
import json
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from PIL import Image, ImageDraw, ImageFont
from src.data.audit import CLASSES, box_error, coordinates, dimensions
from src.data.prepare_yolo import inside, read_csv, sha
from src.data.build_manifest import write_csv
from src.analysis.visual_review import thumbnail_pair, COLORS

WORK = REPO / "reports/audit/china_motorbike_audit_01"
ROOT = REPO / "data/raw/RDD2022"


def main():
    if any((WORK / name).exists() for name in ("visual_check_China_MotorBike.png", "visual_sample.csv")):
        raise FileExistsError(f"Historical visual outputs already exist; refusing to overwrite {WORK}")
    rows = read_csv(WORK / "manifest_China_MotorBike.csv")
    random.Random(42).shuffle(rows)
    boxes = {}
    for row in rows:
        tree = ET.parse(inside(ROOT, row["xml_path"])).getroot()
        width, height = dimensions(tree)
        values = []
        for obj in tree.findall("object"):
            if box_error(tree, obj, "rdd2022"):
                continue
            x0, y0, x1, y1 = coordinates(obj)
            values.append({"class": obj.findtext("name"), "x": (x0+x1)/(2*width), "y": (y0+y1)/(2*height),
                           "w": (x1-x0)/width, "h": (y1-y0)/height})
        boxes[row["image_path"]] = values
    selected, seen = [], set()
    def add(row, reason):
        if row["image_path"] not in seen:
            selected.append({**row, "reason": reason})
            seen.add(row["image_path"])
    for cls in CLASSES:
        candidates = [r for r in rows if int(r[cls])]
        def area(row):
            return min(b["w"]*b["h"] for b in boxes[row["image_path"]] if b["class"] == cls)
        candidates.sort(key=area)
        add(next(r for r in candidates if r["image_path"] not in seen), f"{cls}: smaller box")
        add(next(r for r in reversed(candidates) if r["image_path"] not in seen), f"{cls}: larger box")
    add(next(r for r in rows if r["category"] == "non_target_only" and r["image_path"] not in seen), "Repair only; not a negative")
    add(next(r for r in rows if r["category"] == "mixed" and r["image_path"] not in seen), "mixed target + Repair")
    by_path = {r["image_path"]: r for r in rows}
    pair = next(p for p in read_csv(WORK / "near_duplicate_candidates_with_China.csv")
                if p["country_a"] == p["country_b"] == "China_MotorBike" and p["image_a"] not in seen and p["image_b"] not in seen)
    for key in ("image_a", "image_b"):
        add(by_path[pair[key]], f"same candidate pair, dHash distance={pair['hamming_distance']}")
    assert len(selected) == 12
    assert all(sha(inside(ROOT, r["image_path"])) == r["sha256"] for r in selected)
    columns, cw, ch, margin, gap, header = 3, 720, 490, 18, 14, 112
    sheet = Image.new("RGB", (2*margin+columns*cw+2*gap, header+4*ch+3*gap+margin), "#EEF2F6")
    draw = ImageDraw.Draw(sheet)
    title, regular, small = (ImageFont.load_default(size=s) for s in (25, 17, 14))
    draw.text((margin, 12), "China_MotorBike - train - GT uniquement - aucun modele ni prediction", font=title, fill="#172D44")
    draw.text((margin, 46), "Gauche : original reduit. Droite : toutes les GT. Repair reste hors des quatre classes cibles.", font=regular, fill="#33485B")
    before = dict(COLORS)
    COLORS["Repair"] = "#D72E5C"
    try:
        for i, name in enumerate((*CLASSES, "Repair")):
            draw.rectangle((margin+i*220, 80, margin+i*220+18, 98), fill=COLORS[name])
            draw.text((margin+i*220+28, 78), name, font=regular, fill="#172D44")
        for i, row in enumerate(selected):
            left, top = margin+(i%3)*(cw+gap), header+(i//3)*(ch+gap)
            draw.rounded_rectangle((left, top, left+cw, top+ch), radius=8, fill="white", outline="#CAD5DF")
            values = boxes[row["image_path"]]
            draw.text((left+14, top+10), f"CM{i+1:02} | China_MotorBike | train | 512x512", font=regular, fill="#172D44")
            draw.text((left+14, top+38), Path(row["image_path"]).name, font=small, fill="#33485B")
            draw.text((left+14, top+61), f"{row['category']} | {row['reason']}", font=small, fill="#33485B")
            draw.text((left+14, top+84), "Original", font=small, fill="#33485B")
            draw.text((left+374, top+84), "Verite terrain", font=small, fill="#33485B")
            with Image.open(inside(ROOT, row["image_path"])) as source:
                original, gt = thumbnail_pair(source, values, (332, 300))
            for thumbnail, x in ((original, left+14), (gt, left+374)):
                sheet.paste(thumbnail, (round(x+(332-thumbnail.width)/2), top+110))
                thumbnail.close()
            counts = {c: sum(b["class"] == c for b in values) for c in (*CLASSES, "Repair")}
            draw.text((left+14, top+425), "GT : " + ", ".join(f"{c}x{n}" for c, n in counts.items() if n), font=small, fill="#33485B")
            draw.text((left+14, top+450), "Pas de recadrage, rotation, correction ni reencodage source.", font=small, fill="#33485B")
    finally:
        COLORS.clear()
        COLORS.update(before)
    sheet.save(WORK / "visual_check_China_MotorBike.png", format="PNG")
    sheet.close()
    write_csv(WORK / "visual_sample.csv", ("sample_id", "image_path", "xml_path", "sha256", "category", "reason"),
              [{"sample_id": f"CM{i+1:02}", **{k:r[k] for k in ("image_path", "xml_path", "sha256", "category", "reason")}} for i,r in enumerate(selected)])
    print(json.dumps({"images": len(selected), "class_presence": {c: sum(int(r[c])>0 for r in selected) for c in CLASSES},
                      "candidate_pair": pair, "sheet": str(WORK / "visual_check_China_MotorBike.png")}, indent=2))


if __name__ == "__main__":
    main()
