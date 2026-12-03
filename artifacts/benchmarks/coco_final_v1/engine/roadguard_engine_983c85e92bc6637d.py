def final_safe_ratio(numerator, denominator):

    return (
        numerator / denominator
        if denominator > 0
        else 0.0
    )

def final_iou_xywh(box_a, box_b):

    ax, ay, aw, ah = map(float, box_a)
    bx, by, bw, bh = map(float, box_b)

    intersection_width = max(
        0.0,
        min(ax + aw, bx + bw) - max(ax, bx)
    )

    intersection_height = max(
        0.0,
        min(ay + ah, by + bh) - max(ay, by)
    )

    intersection = (
        intersection_width * intersection_height
    )

    union = aw * ah + bw * bh - intersection

    return final_safe_ratio(
        intersection, union
    )

def final_match_operating(
    ground_truth,
    predictions
):

    active_predictions = sorted(
        [
            prediction
            for prediction in predictions
            if float(prediction["score"])
            >= FINAL_OPERATING_CONF
        ],
        key=lambda item: -float(item["score"])
    )

    unmatched_gt = set(
        range(len(ground_truth))
    )

    class_counts = {
        class_id: {
            "TP": 0,
            "FP": 0,
            "FN": 0
        }
        for class_id in FINAL_CLASS_NAMES
    }

    tp = 0
    fp = 0

    for prediction in active_predictions:

        predicted_class = int(
            prediction["category_id"]
        )

        best_gt = None
        best_iou = -1.0

        for gt_index in sorted(unmatched_gt):

            annotation = ground_truth[gt_index]

            if int(
                annotation["category_id"]
            ) != predicted_class:

                continue

            overlap = final_iou_xywh(
                annotation["bbox"],
                prediction["bbox"]
            )

            if overlap > best_iou:

                best_iou = overlap
                best_gt = gt_index

        if (
            best_gt is not None
            and best_iou >= FINAL_MATCH_IOU
        ):

            unmatched_gt.remove(best_gt)

            tp += 1

            class_counts[
                predicted_class
            ]["TP"] += 1

        else:

            fp += 1

            class_counts[
                predicted_class
            ]["FP"] += 1

    fn = len(unmatched_gt)

    for gt_index in unmatched_gt:

        class_id = int(
            ground_truth[gt_index]["category_id"]
        )

        class_counts[class_id]["FN"] += 1

    assert tp + fn == len(ground_truth)

    assert tp + fp == len(active_predictions)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "class_counts": class_counts
    }

def validate_final_coco_inputs(
    ground_truth,
    predictions
):

    images = ground_truth["images"]
    annotations = ground_truth["annotations"]

    assert images

    image_ids = {
        int(image["id"])
        for image in images
    }

    assert len(image_ids) == len(images)

    annotations_ids = {
        int(annotation["id"])
        for annotation in annotations
    }

    assert len(annotations_ids) == len(annotations)

    categories = {
        int(category["id"]): category["name"]
        for category in ground_truth["categories"]
    }

    assert categories == FINAL_CLASS_NAMES

    image_metadata = {
        int(image["id"]): image
        for image in images
    }

    def validate_box(item):

        image_id = int(item["image_id"])

        assert image_id in image_ids

        assert int(
            item["category_id"]
        ) in FINAL_CLASS_NAMES

        x, y, w, h = map(float, item["bbox"])

        assert all(
            math.isfinite(value)
            for value in [x, y, w, h]
        )

        assert w > 0 and h > 0

        metadata = image_metadata[image_id]

        assert x >= -0.001
        assert y >= -0.001

        assert x + w <= metadata["width"] + 0.001
        assert y + h <= metadata["height"] + 0.001

    for annotation in annotations:

        validate_box(annotation)

        assert annotation.get("iscrowd", 0) == 0

        assert math.isclose(
            float(annotation["area"]),
            float(annotation["bbox"][2])
            * float(annotation["bbox"][3]),
            rel_tol=1e-6,
            abs_tol=1e-6
        )

    per_image_counts = defaultdict(int)

    for prediction in predictions:

        validate_box(prediction)

        score = float(prediction["score"])

        assert math.isfinite(score)
        assert FINAL_SCI_CONF <= score <= 1.0

        per_image_counts[
            int(prediction["image_id"])
        ] += 1

    assert all(
        count <= FINAL_YOLO_MAX_DET
        for count in per_image_counts.values()
    )

    return True

def evaluate_final_predictions(
    ground_truth,
    predictions
):

    assert validate_final_coco_inputs(
        ground_truth,
        predictions
    )

    gt = COCO()

    gt.dataset = copy.deepcopy(
        ground_truth
    )

    gt.dataset.setdefault("info", {})

    with contextlib.redirect_stdout(
        io.StringIO()
    ):

        gt.createIndex()

        if predictions:

            detections = gt.loadRes(
                copy.deepcopy(predictions)
            )

        else:

            detections = COCO()

            detections.dataset = {
                "images": copy.deepcopy(
                    ground_truth["images"]
                ),
                "categories": copy.deepcopy(
                    ground_truth["categories"]
                ),
                "annotations": []
            }

            detections.createIndex()

        evaluator = COCOeval(
            gt,
            detections,
            "bbox"
        )

        evaluator.params.imgIds = sorted(
            gt.getImgIds()
        )

        evaluator.params.catIds = [1, 2, 3, 4]

        evaluator.params.maxDets = (
            FINAL_COCO_MAX_DETS.copy()
        )

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    metrics = {
        "mAP50_95": float(evaluator.stats[0]),
        "mAP50": float(evaluator.stats[1]),
        "mAP75": float(evaluator.stats[2]),
        "AP_small": float(evaluator.stats[3]),
        "AP_medium": float(evaluator.stats[4]),
        "AP_large": float(evaluator.stats[5]),
        "AR100": float(evaluator.stats[8])
    }

    # COCO precision tensor:
    # IoU thresholds, recall thresholds,
    # categories, object sizes, max detections.

    precision_tensor = evaluator.eval["precision"]

    def valid_mean(values):

        valid = values[values >= 0]

        return (
            float(np.mean(valid))
            if valid.size
            else -1.0
        )

    iou50_index = int(
        np.where(
            np.isclose(
                evaluator.params.iouThrs, 0.50
            )
        )[0][0]
    )

    for class_index, class_id in enumerate(
        evaluator.params.catIds
    ):

        name = FINAL_CLASS_NAMES[class_id]

        metrics[f"AP_{name}"] = valid_mean(
            precision_tensor[
                :, :, class_index, 0, -1
            ]
        )

        metrics[f"AP50_{name}"] = valid_mean(
            precision_tensor[
                iou50_index, :, class_index, 0, -1
            ]
        )

    # Operating point metrics at confidence 0.25.

    gt_by_image = defaultdict(list)
    predictions_by_image = defaultdict(list)

    for annotation in ground_truth["annotations"]:

        gt_by_image[
            int(annotation["image_id"])
        ].append(annotation)

    for prediction in predictions:

        predictions_by_image[
            int(prediction["image_id"])
        ].append(prediction)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    negative_images = 0
    negative_images_with_fp = 0
    fp_on_negative_images = 0

    aggregate_classes = {
        class_id: {
            "TP": 0,
            "FP": 0,
            "FN": 0
        }
        for class_id in FINAL_CLASS_NAMES
    }

    image_records = []

    for image in ground_truth["images"]:

        image_id = int(image["id"])

        annotations = gt_by_image[image_id]

        matched = final_match_operating(
            annotations,
            predictions_by_image[image_id]
        )

        total_tp += matched["TP"]
        total_fp += matched["FP"]
        total_fn += matched["FN"]

        negative = not annotations

        if negative:

            negative_images += 1

            negative_images_with_fp += int(
                matched["FP"] > 0
            )

            fp_on_negative_images += matched["FP"]

        for class_id in FINAL_CLASS_NAMES:

            for key in ["TP", "FP", "FN"]:

                aggregate_classes[class_id][key] += (
                    matched["class_counts"][class_id][key]
                )

        image_records.append({
            "image_id": image_id,
            "file_name": image["file_name"],
            "ground_truth": len(annotations),
            "TP": matched["TP"],
            "FP": matched["FP"],
            "FN": matched["FN"],
            "negative_image": negative
        })

    assert total_tp + total_fn == len(
        ground_truth["annotations"]
    )

    active_count = sum(
        float(prediction["score"])
        >= FINAL_OPERATING_CONF
        for prediction in predictions
    )

    assert total_tp + total_fp == active_count

    metrics.update({
        "images": len(ground_truth["images"]),
        "ground_truth_objects": len(
            ground_truth["annotations"]
        ),
        "predictions": len(predictions),

        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,

        "Precision_conf025": final_safe_ratio(
            total_tp,
            total_tp + total_fp
        ),

        "Recall_conf025": final_safe_ratio(
            total_tp,
            total_tp + total_fn
        ),

        "F1_conf025": final_safe_ratio(
            2 * total_tp,
            2 * total_tp + total_fp + total_fn
        ),

        "negative_images": negative_images,

        "negative_images_with_FP": (
            negative_images_with_fp
        ),

        "FP_on_negative_images": (
            fp_on_negative_images
        ),

        "negative_image_FP_rate": final_safe_ratio(
            negative_images_with_fp,
            negative_images
        )
    })

    class_records = []

    for class_id, name in FINAL_CLASS_NAMES.items():

        counts = aggregate_classes[class_id]

        tp = counts["TP"]
        fp = counts["FP"]
        fn = counts["FN"]

        class_records.append({
            "class_id": class_id,
            "class": name,

            "AP50_95": metrics[f"AP_{name}"],
            "AP50": metrics[f"AP50_{name}"],

            "ground_truth": tp + fn,

            "TP": tp,
            "FP": fp,
            "FN": fn,

            "Precision": final_safe_ratio(
                tp, tp + fp
            ),

            "Recall": final_safe_ratio(
                tp, tp + fn
            ),

            "F1": final_safe_ratio(
                2 * tp,
                2 * tp + fp + fn
            )
        })

    return {
        "metrics": metrics,
        "class_records": class_records,
        "image_records": image_records
    }

def final_yolo_to_coco_bbox(
    values,
    image_width,
    image_height
):

    assert len(values) == 4

    cx, cy, bw, bh = map(float, values)

    assert all(
        math.isfinite(value)
        for value in [cx, cy, bw, bh]
    )

    assert image_width > 0
    assert image_height > 0

    assert bw > 0
    assert bh > 0

    assert 0 <= cx <= 1
    assert 0 <= cy <= 1

    assert bw <= 1 + GT_BORDER_EPSILON
    assert bh <= 1 + GT_BORDER_EPSILON

    # Normalized corner coordinates.

    x1 = cx - bw / 2
    y1 = cy - bh / 2

    x2 = cx + bw / 2
    y2 = cy + bh / 2

    # Reject substantial out-of-bounds annotations.
    # Only tiny floating-point border errors are clipped.

    assert x1 >= -GT_BORDER_EPSILON
    assert y1 >= -GT_BORDER_EPSILON

    assert x2 <= 1 + GT_BORDER_EPSILON
    assert y2 <= 1 + GT_BORDER_EPSILON

    clipped = (
        x1 < 0
        or y1 < 0
        or x2 > 1
        or y2 > 1
    )

    x1 = min(max(x1, 0.0), 1.0)
    y1 = min(max(y1, 0.0), 1.0)

    x2 = min(max(x2, 0.0), 1.0)
    y2 = min(max(y2, 0.0), 1.0)

    x = x1 * image_width
    y = y1 * image_height

    width = (x2 - x1) * image_width
    height = (y2 - y1) * image_height

    assert width > 0
    assert height > 0

    bbox = [
        float(x),
        float(y),
        float(width),
        float(height)
    ]

    return bbox, bool(clipped)

def build_final_coco_ground_truth(
    split,
    manifest_rows,
    dataset_root
):

    rows = sorted(
        [
            row
            for row in manifest_rows
            if row["split"] == split
        ],
        key=lambda row: row["image"]
    )

    assert rows

    assert len({
        row["image"] for row in rows
    }) == len(rows)

    assert len({
        row["label"] for row in rows
    }) == len(rows)

    ground_truth = {
        "info": {
            "description": "RoadGuard-OOD " + split,
            "version": "1.0"
        },
        "images": [],
        "annotations": [],
        "categories": [
            dict(category)
            for category in GT_CATEGORIES
        ]
    }

    image_records = []
    clipping_records = []

    annotation_id = 1

    print("\nBUILDING GROUND TRUTH :", split)

    for image_id, row in enumerate(
        rows, start=1
    ):

        image_path = (
            dataset_root / row["image"]
        )

        label_path = (
            dataset_root / row["label"]
        )

        assert image_path.is_file()
        assert label_path.is_file()

        assert sha256_file(image_path) == (
            row["image_sha256"]
        )

        assert sha256_file(label_path) == (
            row["label_sha256"]
        )

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        with Image.open(image_path) as image:

            orientation = int(
                image.getexif().get(274, 1)
            )

            assert orientation in range(1, 9)

            raw_width, raw_height = image.size

            canonical = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            canonical.load()

            width, height = canonical.size

        assert width > 0
        assert height > 0

        # Non-standard EXIF orientation on an annotated
        # image requires explicit annotation-frame review.

        if lines and orientation != 1:

            raise AssertionError(
                f"Annotated non-standard EXIF image "
                f"requires review: {row['image']} "
                f"orientation={orientation}"
            )

        country = Path(
            row["image"]
        ).name.split("__")[0]

        ground_truth["images"].append({
            "id": image_id,
            "file_name": row["image"],
            "width": width,
            "height": height
        })

        image_class_counts = Counter()
        image_clipped_boxes = 0

        for line_number, line in enumerate(
            lines, start=1
        ):

            parts = line.split()

            assert len(parts) == 5, (
                row["label"],
                line_number,
                line
            )

            class_value = float(parts[0])

            assert math.isfinite(class_value)

            class_id = int(class_value)

            assert class_value == class_id
            assert class_id in GT_CLASS_NAMES

            bbox, clipped = final_yolo_to_coco_bbox(
                parts[1:],
                width,
                height
            )

            area = bbox[2] * bbox[3]

            assert area > 0

            ground_truth["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_id + 1,
                "bbox": bbox,
                "area": float(area),
                "iscrowd": 0
            })

            image_class_counts[
                GT_CLASS_NAMES[class_id]
            ] += 1

            if clipped:

                image_clipped_boxes += 1

                clipping_records.append({
                    "split": split,
                    "image_id": image_id,
                    "annotation_id": annotation_id,
                    "image": row["image"],
                    "label": row["label"],
                    "line_number": line_number,
                    "original_annotation": line,
                    "converted_bbox": bbox
                })

            annotation_id += 1

        image_records.append({
            "split": split,
            "image_id": image_id,
            "image": row["image"],
            "label": row["label"],
            "country": country,
            "width": width,
            "height": height,
            "raw_width": raw_width,
            "raw_height": raw_height,
            "exif_orientation": orientation,
            "objects": len(lines),
            "positive_image": bool(lines),
            "negative_image": not bool(lines),
            "D00": image_class_counts["D00"],
            "D10": image_class_counts["D10"],
            "D20": image_class_counts["D20"],
            "D40": image_class_counts["D40"],
            "clipped_boxes": image_clipped_boxes
        })

        if image_id % 200 == 0 or image_id == len(rows):

            print(
                f"  Images : {image_id}/{len(rows)} | "
                f"Objects : "
                f"{len(ground_truth['annotations'])}",
                flush=True
            )

    assert validate_final_coco_inputs(
        ground_truth,
        []
    )

    image_df = pd.DataFrame(image_records)

    clipping_df = pd.DataFrame(
        clipping_records,
        columns=[
            "split",
            "image_id",
            "annotation_id",
            "image",
            "label",
            "line_number",
            "original_annotation",
            "converted_bbox"
        ]
    )

    summary = {
        "split": split,
        "images": len(
            ground_truth["images"]
        ),
        "objects": len(
            ground_truth["annotations"]
        ),
        "positive_images": int(
            image_df["positive_image"].sum()
        ),
        "negative_images": int(
            image_df["negative_image"].sum()
        ),
        "non_standard_exif_images": int(
            (
                image_df["exif_orientation"] != 1
            ).sum()
        ),
        "clipped_boxes": len(clipping_df),
        "class_counts": {
            name: int(image_df[name].sum())
            for name in GT_CLASS_NAMES.values()
        },
        "country_counts": {
            str(country): int(count)
            for country, count
            in image_df["country"]
            .value_counts().items()
        }
    }

    assert (
        summary["positive_images"]
        + summary["negative_images"]
        == summary["images"]
    )

    assert sum(
        summary["class_counts"].values()
    ) == summary["objects"]

    return {
        "ground_truth": ground_truth,
        "image_df": image_df,
        "clipping_df": clipping_df,
        "summary": summary
    }

def final_write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if path.exists():

        existing = load_json(path)

        assert canonical_json(existing) == (
            canonical_json(payload)
        ), f"Existing artifact differs: {path}"

        return sha256_file(path)

    temporary = path.with_name(
        path.name + ".tmp"
    )

    assert not temporary.exists(), (
        f"Interrupted write detected: {temporary}"
    )

    with temporary.open(
        "x", encoding="utf-8"
    ) as handle:

        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":")
        )

        handle.flush()
        os.fsync(handle.fileno())

    assert canonical_json(
        load_json(temporary)
    ) == canonical_json(payload)

    assert not path.exists()

    os.replace(temporary, path)

    return sha256_file(path)

def final_write_csv(path, dataframe):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    content = dataframe.to_csv(index=False)

    if path.exists():

        assert path.read_text(
            encoding="utf-8"
        ) == content, (
            f"Existing CSV differs: {path}"
        )

        return sha256_file(path)

    temporary = path.with_name(
        path.name + ".tmp"
    )

    assert not temporary.exists()

    with temporary.open(
        "x", encoding="utf-8"
    ) as handle:

        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())

    assert temporary.read_text(
        encoding="utf-8"
    ) == content

    assert not path.exists()

    os.replace(temporary, path)

    return sha256_file(path)

def verify_final_files(directory):

    directory = Path(directory)

    checksums = load_json(
        directory / "checksums.json"
    )

    assert checksums

    for filename, expected_hash in checksums.items():

        path = directory / filename

        assert path.is_file(), path

        assert sha256_file(path) == expected_hash, (
            f"Checksum mismatch: {path}"
        )

    return checksums

def prepare_final_split_protocol(
    split,
    ground_truth,
    ground_truth_path,
    manifest_rows
):

    expected_counts = {
        "test_id": 1582,
        "norway_dev": 1600,
        "czech_ood": 2829
    }

    assert split in expected_counts

    assert len(ground_truth["images"]) == (
        expected_counts[split]
    )

    assert validate_final_coco_inputs(
        ground_truth, []
    )

    assert canonical_json(
        load_json(ground_truth_path)
    ) == canonical_json(ground_truth)

    rows = sorted(
        [
            row for row in manifest_rows
            if row["split"] == split
        ],
        key=lambda row: row["image"]
    )

    assert len(rows) == expected_counts[split]

    rows_by_name = {
        row["image"]: row
        for row in rows
    }

    images_by_id = {
        int(image["id"]): image
        for image in ground_truth["images"]
    }

    assert len(rows_by_name) == len(rows)
    assert len(images_by_id) == len(rows)

    assert {
        image["file_name"]
        for image in images_by_id.values()
    } == set(rows_by_name)

    image_ids = sorted(images_by_id)

    image_chunks = [
        image_ids[index:index + FINAL_CHUNK_SIZE]
        for index in range(
            0,
            len(image_ids),
            FINAL_CHUNK_SIZE
        )
    ]

    split_protocol = {
        "schema_version": "1.0",
        "project": "RoadGuard-OOD",

        "parent_protocol_sha256": (
            EXPECTED_PROTOCOL_HASH
        ),

        "candidate_freeze_sha256": (
            EXPECTED_FREEZE_HASH
        ),

        "dataset_manifest_sha256": (
            BENCHMARK_PROTOCOL[
                "dataset_manifest_sha256"
            ]
        ),

        "split": split,

        "ground_truth_sha256": sha256_file(
            ground_truth_path
        ),

        "split_manifest_sha256": payload_hash(rows),

        "images": len(image_ids),

        "ground_truth_objects": len(
            ground_truth["annotations"]
        ),

        "model_order": MODEL_ORDER,

        "checkpoint_hashes": MODEL_HASHES,

        "method": "standard_640",

        "yolo_parameters": SCI_YOLO_PARAMS,

        "image_loader": (
            "PIL_EXIF_transpose_RGB_to_BGR"
        ),

        "operating_confidence": 0.25,
        "matching_iou": 0.50,

        "coco_max_dets": [1, 10, 100],

        "torch_threads": 1,
        "precision": "FP32",
        "device": "cpu",

        "chunk_size": FINAL_CHUNK_SIZE,
        "chunks_per_model": len(image_chunks),

        "scientific_candidate": "B5_DG",

        "candidate_retuning_allowed": False,

        "selection_split": "val_id",

        "sahi": False,
        "wbf": False,
        "tta": False,

        "historical_predictions_reused": False
    }

    protocol_hash = payload_hash(
        split_protocol
    )

    split_root = (
        FINAL_BENCHMARK_ROOT / split
    )

    split_root.mkdir(
        parents=True,
        exist_ok=True
    )

    final_write_json(
        split_root / "protocol.json",
        {
            "protocol": split_protocol,
            "protocol_sha256": protocol_hash
        }
    )

    return {
        "split": split,
        "root": split_root,
        "ground_truth": ground_truth,
        "protocol": split_protocol,
        "protocol_hash": protocol_hash,
        "rows_by_name": rows_by_name,
        "images_by_id": images_by_id,
        "image_ids": image_ids,
        "chunks": image_chunks
    }

def validate_final_image_record(
    record,
    context,
    expected_image_id
):

    assert record["image_id"] == expected_image_id

    metadata = context["images_by_id"][
        expected_image_id
    ]

    assert record["image"] == metadata["file_name"]

    predictions = record["predictions"]

    assert record["detections"] == len(predictions)

    assert len(predictions) <= 300

    assert isinstance(
        record["dropped_degenerate"], int
    )

    assert record["dropped_degenerate"] >= 0

    assert math.isfinite(record["latency_s"])

    assert record["latency_s"] >= 0

    for prediction in predictions:

        assert prediction["image_id"] == (
            expected_image_id
        )

        assert prediction["category_id"] in {
            1, 2, 3, 4
        }

        score = float(prediction["score"])

        assert math.isfinite(score)

        assert 0.001 <= score <= 1

        x, y, w, h = map(
            float, prediction["bbox"]
        )

        assert all(
            math.isfinite(value)
            for value in [x, y, w, h]
        )

        assert w > 0
        assert h > 0

        assert x >= -0.001
        assert y >= -0.001

        assert x + w <= metadata["width"] + 0.001

        assert y + h <= metadata["height"] + 0.001

    return True

def final_chunk_path(model_root, chunk_index):

    return (
        model_root
        / f"chunk_{chunk_index:04d}.json"
    )

def save_final_chunk(
    path,
    model_id,
    context,
    chunk_index,
    image_records
):

    payload = {
        "model": model_id,

        "split": context["split"],

        "checkpoint_sha256": MODEL_HASHES[
            model_id
        ],

        "protocol_sha256": context[
            "protocol_hash"
        ],

        "chunk_index": chunk_index,

        "image_ids": context["chunks"][
            chunk_index
        ],

        "image_records": image_records
    }

    return final_write_json(
        path,
        {
            "payload": payload,

            "payload_sha256": payload_hash(
                payload
            )
        }
    )

def load_final_chunk(
    path,
    model_id,
    context,
    chunk_index
):

    envelope = load_json(path)

    payload = envelope["payload"]

    assert payload_hash(payload) == (
        envelope["payload_sha256"]
    )

    assert payload["model"] == model_id

    assert payload["split"] == context["split"]

    assert payload["checkpoint_sha256"] == (
        MODEL_HASHES[model_id]
    )

    assert payload["protocol_sha256"] == (
        context["protocol_hash"]
    )

    assert payload["chunk_index"] == chunk_index

    expected_ids = context["chunks"][
        chunk_index
    ]

    assert payload["image_ids"] == expected_ids

    records = payload["image_records"]

    assert len(records) == len(expected_ids)

    for record, image_id in zip(
        records, expected_ids
    ):

        assert validate_final_image_record(
            record,
            context,
            image_id
        )

    return records

def recover_final_completed_model(
    model_root,
    model_id,
    context
):

    checksums = verify_final_files(
        model_root
    )

    expected_files = {
        "metrics.json",
        "predictions_coco.json",
        "class_metrics.csv",
        "image_metrics.csv",
        "image_latency.csv"
    }

    expected_files.update({
        f"chunk_{index:04d}.json"
        for index in range(
            len(context["chunks"])
        )
    })

    assert set(checksums) == expected_files

    report = load_json(
        model_root / "metrics.json"
    )

    assert report["status"] == "COMPLETE"
    assert report["model"] == model_id

    assert report["split"] == context["split"]

    assert report["protocol_sha256"] == (
        context["protocol_hash"]
    )

    assert report["checkpoint_sha256"] == (
        MODEL_HASHES[model_id]
    )

    assert report["images"] == len(
        context["image_ids"]
    )

    assert report["ground_truth_objects"] == len(
        context["ground_truth"]["annotations"]
    )

    assert report["TP"] + report["FN"] == (
        report["ground_truth_objects"]
    )

    assert report["predictions_sha256"] == (
        checksums["predictions_coco.json"]
    )

    return report

def run_final_model_benchmark(
    model_id,
    context
):

    split = context["split"]

    model_root = (
        context["root"] / model_id
    )

    model_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Return completed and verified evaluations.

    if (model_root / "checksums.json").exists():

        report = recover_final_completed_model(
            model_root,
            model_id,
            context
        )

        print(
            "RECOVERED COMPLETE MODEL :",
            model_id,
            flush=True
        )

        return report

    print("\n" + "=" * 65)

    print(
        "RUNNING MODEL :",
        model_id,
        "| SPLIT :",
        split,
        flush=True
    )

    all_records = []

    recovered_images = 0
    new_images = 0

    model = None

    start_run = time.perf_counter()

    try:

        for chunk_index, chunk_ids in enumerate(
            context["chunks"]
        ):

            chunk_path = final_chunk_path(
                model_root,
                chunk_index
            )

            # Resume completed chunks.

            if chunk_path.exists():

                records = load_final_chunk(
                    chunk_path,
                    model_id,
                    context,
                    chunk_index
                )

                recovered_images += len(records)

            else:

                # Load model only when inference is needed.

                if model is None:

                    model = load_final_model(
                        model_id
                    )

                    # Warm-up uses validation images only.

                    for warmup_id in PARITY_IDS[:2]:

                        warmup_metadata = VAL_IMAGES[
                            warmup_id
                        ]

                        warmup_row = VAL_ROWS_BY_NAME[
                            warmup_metadata["file_name"]
                        ]

                        predict_final_image(
                            model,
                            warmup_row,
                            warmup_metadata
                        )

                    print(
                        "PASS : model warm-up.",
                        flush=True
                    )

                records = []

                for image_id in chunk_ids:

                    metadata = context[
                        "images_by_id"
                    ][image_id]

                    row = context[
                        "rows_by_name"
                    ][metadata["file_name"]]

                    record = predict_final_image(
                        model,
                        row,
                        metadata
                    )

                    assert validate_final_image_record(
                        record,
                        context,
                        image_id
                    )

                    records.append(record)

                assert len(records) == len(
                    chunk_ids
                )

                save_final_chunk(
                    chunk_path,
                    model_id,
                    context,
                    chunk_index,
                    records
                )

                # Immediately reread the saved checkpoint.

                records = load_final_chunk(
                    chunk_path,
                    model_id,
                    context,
                    chunk_index
                )

                new_images += len(records)

            all_records.extend(records)

            print(
                f"  Chunk "
                f"{chunk_index + 1}/"
                f"{len(context['chunks'])} | "
                f"Images "
                f"{len(all_records)}/"
                f"{len(context['image_ids'])} | "
                f"Recovered={recovered_images} | "
                f"New={new_images}",
                flush=True
            )

    finally:

        if model is not None:
            del model

        gc.collect()

    # Verify complete image coverage.

    processed_ids = [
        record["image_id"]
        for record in all_records
    ]

    assert processed_ids == context["image_ids"]

    assert len(set(processed_ids)) == len(
        processed_ids
    )

    assert recovered_images + new_images == len(
        processed_ids
    )

    # ========================================================
    # 9. AGGREGATE PREDICTIONS
    # ========================================================

    predictions = [
        prediction
        for record in all_records
        for prediction in record["predictions"]
    ]

    assert validate_final_coco_inputs(
        context["ground_truth"],
        predictions
    )

    prediction_hash = final_write_json(
        model_root / "predictions_coco.json",
        predictions
    )

    print(
        "\nEvaluating scientific metrics...",
        flush=True
    )

    result = evaluate_final_predictions(
        context["ground_truth"],
        predictions
    )

    metrics = result["metrics"]

    assert metrics["images"] == len(
        processed_ids
    )

    assert metrics["predictions"] == len(
        predictions
    )

    assert metrics["TP"] + metrics["FN"] == (
        metrics["ground_truth_objects"]
    )

    # ========================================================
    # 10. CLASS AND IMAGE-LEVEL RESULTS
    # ========================================================

    class_df = pd.DataFrame(
        result["class_records"]
    )

    class_df.insert(
        0, "split", split
    )

    class_df.insert(
        0, "model", model_id
    )

    image_df = pd.DataFrame(
        result["image_records"]
    )

    image_df.insert(
        0, "split", split
    )

    image_df.insert(
        0, "model", model_id
    )

    image_df["country"] = (
        image_df["file_name"]
        .map(
            lambda name:
            Path(name).name.split("__")[0]
        )
    )

    latency_df = pd.DataFrame([
        {
            "image_id": record["image_id"],

            "image": record["image"],

            "detections": record["detections"],

            "dropped_degenerate": record[
                "dropped_degenerate"
            ],

            "latency_ms": (
                record["latency_s"] * 1000
            )
        }
        for record in all_records
    ])

    latencies = latency_df[
        "latency_ms"
    ].to_numpy(dtype=float)

    assert len(latencies) == len(
        processed_ids
    )

    assert np.all(np.isfinite(latencies))

    assert np.all(latencies >= 0)

    final_write_csv(
        model_root / "class_metrics.csv",
        class_df
    )

    final_write_csv(
        model_root / "image_metrics.csv",
        image_df
    )

    final_write_csv(
        model_root / "image_latency.csv",
        latency_df
    )

    # ========================================================
    # 11. MODEL METRICS REPORT
    # ========================================================

    report = {
        "schema_version": "1.0",

        "project": "RoadGuard-OOD",

        "model": model_id,

        "split": split,

        "method": "standard_640",

        "protocol_sha256": context[
            "protocol_hash"
        ],

        "parent_protocol_sha256": (
            EXPECTED_PROTOCOL_HASH
        ),

        "candidate_freeze_sha256": (
            EXPECTED_FREEZE_HASH
        ),

        "checkpoint_sha256": MODEL_HASHES[
            model_id
        ],

        "ground_truth_sha256": context[
            "protocol"
        ]["ground_truth_sha256"],

        "predictions_sha256": prediction_hash,

        **metrics,

        "dropped_degenerate": int(
            latency_df[
                "dropped_degenerate"
            ].sum()
        ),

        "latency_mean_ms": float(
            np.mean(latencies)
        ),

        "latency_median_ms": float(
            np.median(latencies)
        ),

        "latency_p95_ms": float(
            np.percentile(latencies, 95)
        ),

        "inference_total_s": float(
            np.sum(latencies) / 1000
        ),

        "chunks_completed": len(
            context["chunks"]
        ),

        "device": "cpu",
        "precision": "FP32",
        "torch_threads": 1,

        "scientific_confidence": 0.001,
        "operating_confidence": 0.25,
        "matching_iou": 0.50,

        "scientific_candidate": "B5_DG",

        "candidate_modified": False,
        "historical_predictions_reused": False,

        "retraining_executed": False,

        "status": "COMPLETE"
    }

    final_write_json(
        model_root / "metrics.json",
        report
    )

    # ========================================================
    # 12. FINAL INTEGRITY VERIFICATION
    # ========================================================

    files_to_verify = [
        "metrics.json",
        "predictions_coco.json",
        "class_metrics.csv",
        "image_metrics.csv",
        "image_latency.csv"
    ]

    files_to_verify.extend([
        f"chunk_{index:04d}.json"
        for index in range(
            len(context["chunks"])
        )
    ])

    checksums = {
        filename: sha256_file(
            model_root / filename
        )
        for filename in files_to_verify
    }

    final_write_json(
        model_root / "checksums.json",
        checksums
    )

    verified_report = (
        recover_final_completed_model(
            model_root,
            model_id,
            context
        )
    )

    print("\n=== MODEL COMPLETED ===")

    print("Model :", model_id)

    for key in [
        "mAP50_95",
        "mAP50",
        "mAP75",
        "Precision_conf025",
        "Recall_conf025",
        "F1_conf025",
        "AP_small",
        "AP_medium",
        "AP_large"
    ]:

        print(
            f"{key:22s} : "
            f"{metrics[key]:.6f}"
        )

    print(
        "Mean latency ms :",
        round(
            report["latency_mean_ms"], 3
        )
    )

    print("Recovered images :", recovered_images)
    print("New images :", new_images)

    print(
        "Current invocation seconds :",
        round(
            time.perf_counter() - start_run,
            3
        )
    )

    print("PASS :", model_id, flush=True)

    return verified_report
