# ============================================================
# ROADGUARD-OOD
# UL.05 - B5 CONTROL NATIVE ULTRALYTICS VALIDATION
# ============================================================

import gc
import os
import json
import math
import time

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO
from IPython.display import display

print("=" * 70)
print("ROADGUARD-OOD - NATIVE ULTRALYTICS VALIDATION")
print("=" * 70)

ULTRA_VALIDATION_ENGINE_READY = False
ULTRA_B5_CONTROL_READY = False

# ============================================================
# 1. VERIFY SCIENTIFIC CONTEXT
# ============================================================

assert globals().get("ULTRA_MODELS_READY") is True

assert globals().get("ULTRA_DATASETS_READY") is True

assert globals().get("ULTRA_HISTORY_READY") is True

assert ultralytics.__version__ == "8.4.218"

assert len(ULTRA_MODELS) == 7

assert len(ULTRA_DATA_YAMLS) == 4

assert payload_hash(BENCHMARK_PROTOCOL) == (
    EXPECTED_PROTOCOL_HASH
)

assert payload_hash(CANDIDATE_FREEZE) == (
    EXPECTED_FREEZE_HASH
)

assert CANDIDATE_FREEZE["candidate_model"] == "B5_DG"

assert CANDIDATE_FREEZE["candidate_frozen"] is True

print("PASS : frozen scientific context verified.")

# ============================================================
# 2. DEFINE NATIVE ULTRALYTICS PROTOCOL
# ============================================================

DEVICE = (
    0 if torch.cuda.is_available()
    else "cpu"
)

# Use a bounded number of CPU threads.
# This setting belongs only to the native benchmark.

ULTRA_CPU_THREADS = min(
    4,
    os.cpu_count() or 1
)

torch.set_num_threads(
    ULTRA_CPU_THREADS
)

torch.manual_seed(42)

np.random.seed(42)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(42)

ULTRA_VAL_PARAMS = {

    "imgsz": 640,

    "batch": 16,

    "conf": 0.001,

    "iou": 0.70,

    "max_det": 300,

    "device": DEVICE,

    "half": False,

    "rect": True,

    "augment": False,

    "agnostic_nms": False,

    "single_cls": False,

    "workers": 2,

    "seed": 42,

    "deterministic": True,

    "plots": True,

    # Explicitly disable external JSON evaluation.
    # The primary results must be native metrics.

    "save_json": False,

    "save_txt": False,

    "save_conf": False,

    "verbose": True,

    "split": "val"
}

ULTRA_PROTOCOL = {

    "schema_version": "1.0",

    "project": "RoadGuard-OOD",

    "framework": "Ultralytics",

    "method": "native_model_val",

    "evaluator": "ultralytics_native",

    "ultralytics_version": (
        ultralytics.__version__
    ),

    "python_version": sys.version,

    "torch_version": torch.__version__,

    "numpy_version": np.__version__,

    "device": DEVICE,

    "cpu_threads": torch.get_num_threads(),

    "validation_parameters": ULTRA_VAL_PARAMS,

    "model_hashes": MODEL_HASHES,

    "dataset_manifest_sha256": (
        BENCHMARK_PROTOCOL[
            "dataset_manifest_sha256"
        ]
    ),

    "yaml_hashes": {

        split: sha256_file(path)

        for split, path in (
            ULTRA_DATA_YAMLS.items()
        )
    },

    "candidate_freeze_sha256": (
        EXPECTED_FREEZE_HASH
    ),

    "scientific_candidate": "B5_DG",

    "selection_split": "val_id",

    "training_allowed": False,

    "ood_retuning_allowed": False,

    "metric_definition": {

        "map": "native_ultralytics_box_map",

        "precision": "native_ultralytics_box_mp",

        "recall": "native_ultralytics_box_mr",

        "f1": "mean_native_per_class_f1"

    }
}

ULTRA_PROTOCOL_HASH = payload_hash(
    ULTRA_PROTOCOL
)

# Use a separate directory for each distinct protocol.
# A future GPU protocol cannot silently overwrite CPU runs.

ULTRA_NATIVE_ROOT = (

    ULTRA_RESULTS_ROOT

    / "native_benchmark"

    / ULTRA_PROTOCOL_HASH[:16]
)

ULTRA_NATIVE_ROOT.mkdir(

    parents=True,

    exist_ok=True
)

protocol_path = (
    ULTRA_NATIVE_ROOT / "protocol.json"
)

protocol_envelope = {

    "protocol": ULTRA_PROTOCOL,

    "protocol_sha256": ULTRA_PROTOCOL_HASH
}

if protocol_path.exists():

    assert load_json(protocol_path) == (
        protocol_envelope
    )

else:

    protocol_path.write_text(

        canonical_json(protocol_envelope),

        encoding="utf-8"
    )

print("\n=== NATIVE VALIDATION PROTOCOL ===")

print(
    json.dumps(
        ULTRA_VAL_PARAMS,
        indent=2
    )
)

print("Protocol SHA256 :", ULTRA_PROTOCOL_HASH)

print("Device :", DEVICE)

print("CPU threads :", torch.get_num_threads())

print("Results root :", ULTRA_NATIVE_ROOT)

# ============================================================
# 3. EXPECTED DATASET STATISTICS
# ============================================================

ULTRA_EXPECTED_DATASETS = {

    "val_id": {

        "images": 1583,

        "objects": 2353,

        "negative_images": 472,

        "class_counts": [

            529, 428, 825, 571
        ]
    },

    "test_id": {

        "images": 1582,

        "objects": 2302,

        "negative_images": 472,

        "class_counts": [

            540, 410, 815, 537
        ]
    },

    "norway_dev": {

        "images": 1600,

        "objects": 2307,

        "negative_images": 1029,

        "class_counts": [

            1749, 369, 86, 103
        ]
    },

    "czech_ood": {

        "images": 2829,

        "objects": 1745,

        "negative_images": 1757,

        "class_counts": [

            988, 399, 161, 197
        ]
    }
}

# ============================================================
# 4. PERSISTENT RESULT UTILITIES
# ============================================================

def ultra_atomic_json(path, payload):

    path = Path(path)

    path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    if path.exists():

        assert load_json(path) == payload

        return sha256_file(path)

    temporary = path.with_name(

        path.name + ".tmp"
    )

    assert not temporary.exists(), temporary

    with temporary.open(

        "x",

        encoding="utf-8"

    ) as handle:

        handle.write(

            canonical_json(payload)
        )

        handle.flush()

        os.fsync(handle.fileno())

    assert load_json(temporary) == payload

    os.replace(temporary, path)

    return sha256_file(path)


def ultra_verify_results(root):

    root = Path(root)

    checksums = load_json(

        root / "checksums.json"
    )

    assert checksums

    for filename, expected_hash in (
        checksums.items()
    ):

        relative = normalize_path(filename)

        path = root / relative

        assert path.is_file(), path

        assert sha256_file(path) == (
            expected_hash
        ), path

    return checksums


def ultra_read_completed(model_id, split):

    root = (

        ULTRA_NATIVE_ROOT

        / split

        / model_id
    )

    metrics_path = root / "metrics.json"

    checksum_path = root / "checksums.json"

    if not checksum_path.exists():

        return None

    ultra_verify_results(root)

    report = load_json(metrics_path)

    assert report["status"] == "COMPLETE"

    assert report["model"] == model_id

    assert report["split"] == split

    assert report["protocol_sha256"] == (
        ULTRA_PROTOCOL_HASH
    )

    assert report["checkpoint_sha256"] == (
        MODEL_HASHES[model_id]
    )

    assert report["images"] == (
        ULTRA_EXPECTED_DATASETS[split]["images"]
    )

    return report

# ============================================================
# 5. NATIVE VALIDATION ENGINE
# ============================================================

def run_ultra_native_validation(model_id, split):

    assert model_id in MODEL_ORDER

    assert split in ULTRA_DATA_YAMLS

    expected = ULTRA_EXPECTED_DATASETS[split]

    checkpoint_path = ULTRA_MODELS[model_id]

    yaml_path = ULTRA_DATA_YAMLS[split]

    assert sha256_file(checkpoint_path) == (
        MODEL_HASHES[model_id]
    )

    assert sha256_file(yaml_path) == (
        ULTRA_PROTOCOL["yaml_hashes"][split]
    )

    previous_report = ultra_read_completed(

        model_id,

        split
    )

    if previous_report is not None:

        print(

            f"RECOVERED : {model_id} | {split}"
        )

        return previous_report

    print("\n" + "=" * 70)

    print(

        f"NATIVE VALIDATION : "
        f"{model_id} | {split}"
    )

    print("=" * 70)

    # Separate each attempt so that an interrupted
    # validation cannot overwrite earlier outputs.

    timestamp = datetime.now(

        timezone.utc

    ).strftime("%Y%m%dT%H%M%S_%fZ")

    result_root = (

        ULTRA_NATIVE_ROOT

        / split

        / model_id
    )

    result_root.mkdir(

        parents=True,

        exist_ok=True
    )

    attempt_root = (

        result_root

        / "attempts"

        / timestamp
    )

    attempt_root.mkdir(

        parents=True,

        exist_ok=False
    )

    observed = {}

    def capture_validation_state(validator):

        observed["images"] = int(
            validator.seen
        )

        dataset = validator.dataloader.dataset

        observed["dataset_length"] = len(
            dataset
        )

        observed["image_files"] = [

            str(Path(path).resolve())

            for path in dataset.im_files
        ]

        observed["negative_images"] = sum(

            len(label["cls"]) == 0

            for label in dataset.labels
        )

        observed["runtime_arguments"] = (
            metadata_to_json(
                vars(validator.args)
            )
        )

    model = YOLO(
        str(checkpoint_path)
    )

    model.add_callback(

        "on_val_end",

        capture_validation_state
    )

    try:

        start = time.perf_counter()

        results = model.val(

            data=str(yaml_path),

            project=str(attempt_root),

            name="validation",

            exist_ok=False,

            **ULTRA_VAL_PARAMS
        )

        elapsed = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # Verify that native validation processed exactly
        # the expected dataset.
        # ----------------------------------------------------

        assert observed.get("images") == (
            expected["images"]
        ), observed.get("images")

        assert observed.get("dataset_length") == (
            expected["images"]
        )

        expected_image_paths = {

            str(

                (
                    ULTRA_DATASET_ROOT
                    / row["image"]
                ).resolve()
            )

            for row in ULTRA_DATA_ROWS

            if row["split"] == split
        }

        assert len(
            observed["image_files"]
        ) == expected["images"]

        assert set(
            observed["image_files"]
        ) == expected_image_paths

        assert observed["negative_images"] == (
            expected["negative_images"]
        )

        actual_class_counts = np.asarray(

            results.nt_per_class,

            dtype=int

        ).tolist()

        assert actual_class_counts == (
            expected["class_counts"]
        ), {

            "expected": expected["class_counts"],

            "actual": actual_class_counts
        }

        actual_objects = sum(
            actual_class_counts
        )

        assert actual_objects == (
            expected["objects"]
        )

        print(

            "PASS : native dataset coverage verified."
        )

        # ----------------------------------------------------
        # Native Ultralytics metrics.
        # ----------------------------------------------------

        box = results.box

        precision = float(box.mp)

        recall = float(box.mr)

        map50 = float(box.map50)

        map75 = float(box.map75)

        map50_95 = float(box.map)

        f1_values = np.asarray(

            box.f1,

            dtype=float
        )

        assert len(f1_values) > 0

        native_mean_f1 = float(

            f1_values.mean()
        )

        metrics_to_validate = [

            precision,

            recall,

            map50,

            map75,

            map50_95,

            native_mean_f1
        ]

        assert all(

            math.isfinite(value)

            and 0 <= value <= 1

            for value in metrics_to_validate
        )

        # ----------------------------------------------------
        # Native per-class results.
        # ----------------------------------------------------

        class_rows = []

        ap_class_indices = list(

            map(
                int,
                box.ap_class_index
            )
        )

        assert set(
            ap_class_indices
        ) == {0, 1, 2, 3}

        for metric_index, class_id in enumerate(
            ap_class_indices
        ):

            p, r, ap50, ap = (
                box.class_result(
                    metric_index
                )
            )

            class_rows.append({

                "model": model_id,

                "split": split,

                "class_id": class_id,

                "class": EXPECTED_CLASS_NAMES[
                    class_id
                ],

                "ground_truth": (
                    actual_class_counts[
                        class_id
                    ]
                ),

                "Precision": float(p),

                "Recall": float(r),

                "F1": float(
                    f1_values[metric_index]
                ),

                "AP50": float(ap50),

                "AP50_95": float(ap)
            })

        class_df = pd.DataFrame(

            class_rows

        ).sort_values("class_id")

        # Native speed measurements are kept separate
        # from the COCO benchmark wall-clock latencies.

        speed = {

            str(key): float(value)

            for key, value in (
                results.speed.items()
            )
        }

        historical_map = finite_metric(

            ULTRA_CHECKPOINT_METADATA[
                model_id
            ]["train_metrics"].get(
                "metrics/mAP50-95(B)"
            )
        )

        report = {

            "schema_version": "1.0",

            "project": "RoadGuard-OOD",

            "model": model_id,

            "split": split,

            "framework": "Ultralytics",

            "evaluator": "ultralytics_native",

            "method": "native_model_val",

            "ultralytics_version": (
                ultralytics.__version__
            ),

            "protocol_sha256": (
                ULTRA_PROTOCOL_HASH
            ),

            "checkpoint_sha256": (
                MODEL_HASHES[model_id]
            ),

            "dataset_manifest_sha256": (
                ULTRA_PROTOCOL[
                    "dataset_manifest_sha256"
                ]
            ),

            "yaml_sha256": (
                sha256_file(yaml_path)
            ),

            "images": observed["images"],

            "ground_truth_objects": actual_objects,

            "negative_images": (
                observed["negative_images"]
            ),

            "class_counts": {

                EXPECTED_CLASS_NAMES[i]: count

                for i, count in enumerate(
                    actual_class_counts
                )
            },

            "Precision": precision,

            "Recall": recall,

            "F1_native_macro": native_mean_f1,

            "mAP50": map50,

            "mAP75": map75,

            "mAP50_95": map50_95,

            "native_results_dict": (

                metadata_to_json(
                    results.results_dict
                )
            ),

            "native_speed_ms_per_image": speed,

            "validation_wall_time_seconds": (
                float(elapsed)
            ),

            "device": DEVICE,

            "historical_checkpoint_mAP50_95": (
                historical_map
            ),

            "historical_split_confirmed": False,

            "scientific_candidate": "B5_DG",

            "retraining_executed": False,

            "original_models_modified": False,

            "coco_results_modified": False,

            "attempt_directory": str(
                attempt_root
            ),

            "status": "COMPLETE"
        }

        # ----------------------------------------------------
        # Save this completed model/split evaluation.
        # ----------------------------------------------------

        class_df.to_csv(

            result_root / "class_metrics.csv",

            index=False
        )

        pd.DataFrame([

            {

                "image": path
            }

            for path in sorted(
                observed["image_files"]
            )

        ]).to_csv(

            result_root / "validated_images.csv",

            index=False
        )

        ultra_atomic_json(

            result_root / "runtime_arguments.json",

            observed["runtime_arguments"]
        )

        ultra_atomic_json(

            result_root / "metrics.json",

            report
        )

        checksums = {}

        for filename in [

            "metrics.json",

            "class_metrics.csv",

            "validated_images.csv",

            "runtime_arguments.json"
        ]:

            checksums[filename] = sha256_file(

                result_root / filename
            )

        for path in attempt_root.rglob("*"):

            if path.is_file():

                relative_path = (

                    path.relative_to(result_root)

                    .as_posix()
                )

                checksums[relative_path] = (
                    sha256_file(path)
                )

        ultra_atomic_json(

            result_root / "checksums.json",

            checksums
        )

        ultra_verify_results(result_root)

        assert sha256_file(checkpoint_path) == (

            MODEL_HASHES[model_id]
        )

        print("\n=== NATIVE MODEL COMPLETED ===")

        print("Model :", model_id)

        print("Split :", split)

        print("Images :", observed["images"])

        print("Ground truth objects :", actual_objects)

        print(f"Precision : {precision:.6f}")

        print(f"Recall : {recall:.6f}")

        print(f"F1 native : {native_mean_f1:.6f}")

        print(f"mAP50 : {map50:.6f}")

        print(f"mAP75 : {map75:.6f}")

        print(f"mAP50-95 : {map50_95:.6f}")

        print(
            "Validation seconds :",
            round(elapsed, 3)
        )

        print("Saved to :", result_root)

        print("PASS : native validation saved.")

        return report

    finally:

        del model

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


ULTRA_VALIDATION_ENGINE_READY = True

# ============================================================
# 6. B5 CONTROL - VALIDATION ID
# ============================================================

B5_CONTROL_VAL_REPORT = (

    run_ultra_native_validation(

        "B5_Control",

        "val_id"
    )
)

# ============================================================
# 7. B5 CONTROL - TEST ID
# ============================================================

B5_CONTROL_TEST_REPORT = (

    run_ultra_native_validation(

        "B5_Control",

        "test_id"
    )
)

# ============================================================
# 8. COMPARE NATIVE AND COCO RESULTS
# ============================================================

FINAL_COCO_ROOT = (

    FINAL_ROOT

    / "DL_F6_final_benchmark_v1"
)

comparison_rows = []

for split, ultra_report in [

    (
        "val_id",

        B5_CONTROL_VAL_REPORT
    ),

    (
        "test_id",

        B5_CONTROL_TEST_REPORT
    )
]:

    if split == "val_id":

        coco_root = (

            BENCHMARK_ROOT

            / "B5_Control"
        )

    else:

        coco_root = (

            FINAL_COCO_ROOT

            / "test_id"

            / "B5_Control"
        )

    coco_checksums = load_json(

        coco_root / "checksums.json"
    )

    coco_metrics_path = (

        coco_root / "metrics.json"
    )

    assert sha256_file(

        coco_metrics_path

    ) == coco_checksums["metrics.json"]

    coco_report = load_json(

        coco_metrics_path
    )

    assert coco_report["model"] == "B5_Control"

    assert coco_report["split"] == split

    assert coco_report["checkpoint_sha256"] == (

        MODEL_HASHES["B5_Control"]
    )

    native_map = ultra_report["mAP50_95"]

    coco_map = coco_report["mAP50_95"]

    comparison_rows.append({

        "model": "B5_Control",

        "split": split,

        "Ultralytics_mAP50_percent": (

            ultra_report["mAP50"] * 100
        ),

        "COCO_mAP50_percent": (

            coco_report["mAP50"] * 100
        ),

        "Ultralytics_mAP50_95_percent": (

            native_map * 100
        ),

        "COCO_mAP50_95_percent": (

            coco_map * 100
        ),

        "Native_minus_COCO_points": (

            (native_map - coco_map) * 100
        ),

        "historical_checkpoint_mAP50_95_percent": (

            23.901

            if split == "val_id"

            else None
        ),

        "identical_predictions_comparison": False,

        "comparison_type": (

            "complete_native_vs_coco_pipeline"
        )
    })

ULTRA_B5_CONTROL_COMPARISON_DF = (

    pd.DataFrame(comparison_rows)
)

print("\n=== B5 CONTROL - NATIVE VS COCO ===")

display(

    ULTRA_B5_CONTROL_COMPARISON_DF.round(6)
)

# ============================================================
# 9. SAVE B5 CONTROL SUMMARY
# ============================================================

summary_timestamp = datetime.now(

    timezone.utc

).strftime("%Y%m%dT%H%M%S_%fZ")

B5_CONTROL_SUMMARY_ROOT = (

    ULTRA_NATIVE_ROOT

    / "summaries"

    / "b5_control"

    / summary_timestamp
)

B5_CONTROL_SUMMARY_ROOT.mkdir(

    parents=True,

    exist_ok=False
)

ULTRA_B5_CONTROL_COMPARISON_DF.to_csv(

    B5_CONTROL_SUMMARY_ROOT

    / "b5_control_native_vs_coco.csv",

    index=False
)

summary_report = {

    "model": "B5_Control",

    "historical_checkpoint_mAP50_95": 0.23901,

    "val_id_native_mAP50_95": (

        B5_CONTROL_VAL_REPORT["mAP50_95"]
    ),

    "test_id_native_mAP50_95": (

        B5_CONTROL_TEST_REPORT["mAP50_95"]
    ),

    "completed_native_evaluations": 2,

    "protocol_sha256": ULTRA_PROTOCOL_HASH,

    "scientific_candidate": "B5_DG",

    "candidate_modified": False,

    "retraining_executed": False,

    "coco_results_modified": False,

    "limitations": [

        "Native and COCO pipelines may generate "
        "different predictions.",

        "Native precision, recall and F1 must not "
        "be confused with fixed-confidence COCO "
        "operating metrics.",

        "This comparison does not isolate "
        "the evaluator-only effect.",

        "Historical dataset identity remains "
        "unconfirmed."
    ],

    "status": "B5_CONTROL_NATIVE_ID_COMPLETE"
}

ultra_atomic_json(

    B5_CONTROL_SUMMARY_ROOT

    / "summary_report.json",

    summary_report
)

summary_checksums = {

    path.name: sha256_file(path)

    for path in B5_CONTROL_SUMMARY_ROOT.iterdir()

    if path.is_file()
}

ultra_atomic_json(

    B5_CONTROL_SUMMARY_ROOT

    / "checksums.json",

    summary_checksums
)

ultra_verify_results(

    B5_CONTROL_SUMMARY_ROOT
)

ULTRA_B5_CONTROL_READY = True

# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("B5 CONTROL - NATIVE ULTRALYTICS SUMMARY")

print("=" * 70)

print("Historical mAP50-95 : 23.901 %")

print(

    "Native Val ID mAP50-95 :",

    round(

        B5_CONTROL_VAL_REPORT["mAP50_95"]

        * 100,

        6
    ),

    "%"
)

print(

    "Native Test ID mAP50-95 :",

    round(

        B5_CONTROL_TEST_REPORT["mAP50_95"]

        * 100,

        6
    ),

    "%"
)

print("Native evaluations completed : 2")

print("Total evaluated images : 3165")

print("Device :", DEVICE)

print("Frozen candidate : B5_DG")

print("Candidate modified : False")

print("Retraining executed : False")

print("COCO results modified : False")

print(

    "Native validation engine ready :",

    ULTRA_VALIDATION_ENGINE_READY
)

print(

    "B5 Control ready :",

    ULTRA_B5_CONTROL_READY
)

print("Saved to :", B5_CONTROL_SUMMARY_ROOT)

print("\n" + "=" * 70)

print("PASS : UL.05 B5 CONTROL NATIVE ID COMPLETE.")

print("=" * 70)

# END OF CELL UL.05