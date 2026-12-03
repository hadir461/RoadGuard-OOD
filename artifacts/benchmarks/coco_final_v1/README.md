# RoadGuard-OOD - Final COCO Scientific Results

## Scope

- Seven trained YOLO11 models.
- Four evaluation domains.
- 28 completed harmonized evaluations.
- 53,158 image-model evaluations.
- 399 verified Czech evaluation chunks.

## Models

B0, B1, B2, B3, B4, B5_Control, B5_DG.

## Domains

- val_id: 1,583 images.
- test_id: 1,582 images.
- norway_dev: 1,600 images.
- czech_ood: 2,829 images.

## Scientific protocol

- YOLO inference resolution: 640.
- Inference confidence: 0.001.
- NMS IoU: 0.70.
- Maximum YOLO detections: 300.
- COCO evaluation maxDets: [1, 10, 100].
- Operating confidence: 0.25.
- Operating matching IoU: 0.50.
- CPU FP32 inference.

## Scientific selection

B5_DG was selected using Validation ID before the final
external-domain benchmark. External-domain rankings
do not modify this selection.

## Main findings

- B5_DG has the highest Validation ID COCO mAP50-95.
- B5_Control has the highest Test ID and Norway DEV
  COCO mAP50-95.
- B4 has the highest Czech OOD COCO mAP50-95.
- B5_DG has the highest Czech OOD F1-score.
- External-domain generalization remains challenging.

## Archive contents

- benchmarks/: model-level results and domain summaries.
- ground_truth/: original COCO ground truth annotations.
- protocol/: harmonized scientific protocol.
- candidate_freeze/: original scientific selection.
- engine/: persistent evaluation engine source.
- recovery/: runtime recovery and parity evidence.
- summary/: index of final scientific tables and figures.
- archive_manifest.json: source file integrity manifest.

The original trained weights and raw images are not
duplicated in this archive.

The persistent engine is preserved as source code,
not as a standalone executable.

Native Ultralytics results must be archived separately.

## Limitations

Norway DEV is not a blind external test.
Historical Czech evaluations already existed.
Latency comparisons depend on runtime conditions.
The results do not prove a statistically significant
or causal effect of the DG strategy.

## Integrity

Verify the external ZIP SHA256 checksum before extraction.
Verify every exported source file against archive_manifest.json.
