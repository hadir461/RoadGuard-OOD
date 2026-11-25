"""Compare two real E4 receipts only; never validate, infer or export ONNX."""

import argparse
import csv
import json
import math
from pathlib import Path

if __package__:
    from . import e4_validate as common
else:
    import e4_validate as common


def at_least(value, threshold):
    return value >= threshold or math.isclose(value, threshold, abs_tol=1e-12, rel_tol=0)


def compare(a, b):
    for r, size in ((a, 640), (b, 896)):
        if (r.get("schema") != "roadguard_E4_metrics_v1" or r.get("complete") is not True
            or r.get("imgsz") != size or r.get("split") != "val" or r.get("images_seen") != 1583
            or r.get("checkpoint_sha256") != common.B2_SHA or r.get("manifest_sha256") != common.VAL_SHA
            or r.get("versions", {}).get("ultralytics") != common.VERSION or r.get("validation") != common.EXPECTED):
            raise ValueError("Invalid E4 receipt/provenance; only the frozen ID validation is allowed")
        if type(r.get("batch")) is not int or r["batch"] <= 0:
            raise ValueError("Both runs require the same positive integer batch")
        if r.get("script_sha256") != common.digest(common.__file__):
            raise ValueError("Validation script differs from the one used for the real receipts")
        common.validate_effective(r["effective_args"], r["batch"], size)
        metrics = r["metrics"]
        for key in ("precision", "recall", "map50", "map50_95"):
            if not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1:
                raise ValueError("Invalid global metric")
        for key in ("per_class_map50", "per_class_map50_95"):
            if set(metrics[key]) != set(common.CLASSES) or not all(math.isfinite(v) and 0 <= v <= 1 for v in metrics[key].values()):
                raise ValueError("Missing/invalid class metrics")
            if abs(sum(metrics[key].values())/4 - metrics[key.removeprefix("per_class_")]) > 1e-8:
                raise ValueError("Global/class AP inconsistency")
        if r.get("instances") != [common.EXPECTED["instances"][c] for c in common.CLASSES]:
            raise ValueError("Evaluated annotation counts differ")
    for key in ("batch", "checkpoint_sha256", "manifest_sha256", "protocol_sha256", "script_sha256", "versions", "gpu", "validation"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Paired evaluation mismatch: {key}")
    if {k: v for k, v in a["effective_args"].items() if k not in {"imgsz", "name", "save_dir"}} != {
        k: v for k, v in b["effective_args"].items() if k not in {"imgsz", "name", "save_dir"}}:
        raise ValueError("Effective options differ beyond resolution/output name")
    baseline = common.baseline_check(a["metrics"])
    gains = {c: b["metrics"]["per_class_map50_95"][c]-a["metrics"]["per_class_map50_95"][c] for c in common.CLASSES}
    global_gain = b["metrics"]["map50_95"]-a["metrics"]["map50_95"]
    criteria = {"baseline_compatible": baseline["ok"], "global_gain_ge_0_015": at_least(global_gain, .015),
                "D20_or_D40_gain_ge_0_01": any(at_least(gains[c], .01) for c in ("D20", "D40")),
                "no_class_drop_gt_0_01": all(at_least(gain, -.01) for gain in gains.values()),
                "same_frozen_weights_labels_split": True,
                "ONNX_and_target_CPU_ratio_le_2": "NOT_VERIFIED_IN_THIS_MISSION"}
    metrics_pass = all(value is True for key, value in criteria.items() if key != "ONNX_and_target_CPU_ratio_le_2")
    return {"criteria": criteria, "baseline_check": baseline, "global_map50_95_gain": global_gain,
            "class_map50_95_gains": gains,
            "status": "CANDIDATE_896_PENDING_TARGET_CPU_ONNX" if metrics_pass else "NO_GO_896_KEEP_640",
            "deployment_resolution": 640, "deployment_change_approved": False,
            "note": "GPU gains cannot approve deployment. Target-machine ONNX feasibility and CPU latency <=2x remain required."}


def load_receipt(path):
    path = Path(path).resolve()
    receipt = json.loads(path.read_text(encoding="utf-8"))
    artifacts = receipt.get("native_artifacts_sha256", {})
    if not artifacts:
        raise ValueError("Missing native Ultralytics artifact inventory")
    for name, expected in artifacts.items():
        if common.digest(common.safe_path(path.parent, name)) != expected:
            raise ValueError("Native output SHA mismatch")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run640", type=Path, required=True)
    parser.add_argument("--run896", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = load_receipt(args.run640), load_receipt(args.run896)
    result = compare(a, b)
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(p.parent.resolve()) or p.parent.resolve().is_relative_to(output) for p in (args.run640, args.run896)):
        raise ValueError("Comparison output must be NEW and separate from both native runs")
    output.mkdir(parents=True)
    common.write_json(output / "E4_decision.json", {**result, "input_sha256": {"640": common.digest(args.run640), "896": common.digest(args.run896)}})
    table = []
    for key in ("precision", "recall", "map50", "map50_95"):
        table.append(dict(metric=key, class_name="all", value640=a["metrics"][key], value896=b["metrics"][key], delta=b["metrics"][key]-a["metrics"][key]))
    for key in ("map50", "map50_95"):
        for c in common.CLASSES:
            x, y = a["metrics"]["per_class_"+key][c], b["metrics"]["per_class_"+key][c]
            table.append(dict(metric=key, class_name=c, value640=x, value896=y, delta=y-x))
    for key in ("inference", "preprocess", "postprocess"):
        x, y = a["speed_ms_per_image"].get(key), b["speed_ms_per_image"].get(key)
        table.append(dict(metric=f"GPU_evaluator_{key}_ms_per_image", class_name="all", value640=x, value896=y, delta=y-x if x is not None and y is not None else ""))
    for key in ("validation_wall_seconds", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
        x, y = a.get(key), b.get(key)
        table.append(dict(metric=key, class_name="all", value640=x, value896=y, delta=y-x if x is not None and y is not None else ""))
    with (output / "E4_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = ["# E4 : comparaison ID B2 640/896", "", f"Décision : {result['status']}.",
             "Résolution de démonstration maintenue à 640. ONNX et latence CPU cible non vérifiés ici.",
             "Les P/R sont ceux de l'évaluateur Ultralytics, pas un diagnostic à seuil 0,25.",
             "La durée GPU par image de l'évaluateur n'est pas une latence CPU ni une mesure bout en bout en service.",
             "Aucune conclusion OOD : seuls India/Japan en validation sont évalués.", "", "```json", json.dumps(result, indent=2), "```", ""]
    (output / "E4_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
