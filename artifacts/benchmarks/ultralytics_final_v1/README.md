# RoadGuard-OOD - Final Ultralytics Results v1

## Purpose

Complete native Ultralytics evaluation archive
for the seven original RoadGuard-OOD models.

## Models

- B0
- B1
- B2
- B3
- B4
- B5_Control
- B5_DG

## Evaluation domains

- Validation ID: 1583 images
- Test ID: 1582 images
- Norway DEV: 1600 images
- Czech OOD: 2829 images

## Evaluation totals

- Evaluation dataset entries: 7594
- Native evaluations: 28/28
- Native image-model evaluations: 53158
- Separate COCOeval evaluations: 28/28
- Combined image-model evaluations: 106316

## Scientific decision

Frozen scientific candidate: B5_DG.
Selection split: Validation ID.
No champion promotion was performed.

## Observed native mAP50-95 leaders

- Validation ID: B5_DG
- Test ID: B5_Control
- Norway DEV: B5_Control
- Czech OOD: B5_DG

## Archive organization

benchmarks/
    Verified completed model/split evaluations.

historical/
    Recovered historical checkpoint metadata.

setup/
    Original verified setup artifacts.

dataset_preparation/
    Verified evaluation preparation artifacts.

protocol/
    Native evaluation protocol and candidate freeze.

engine/
    Original validation cell and source provenance.
    This source is not a standalone executable pipeline.

summaries/
    Verified scientific tables, figures and reports.

summary/index.json
    Entry point for the final scientific results.

archive_manifest.json
    File-level SHA256 and size inventory.

## Important limitations

Norway DEV is not a blind external test.

Strict blind-test status for Czech OOD is not established.

The native and COCO pipelines independently generate
predictions. Native precision, recall and macro F1
must not be confused with fixed-confidence metrics.

UL.09 compares identical archived predictions
on Validation ID only.

Historical dataset identity remains unconfirmed.

DG results are descriptive and do not establish
statistical significance or isolated causal attribution.

The observed CPU latencies are environment dependent.

The archive does not include raw datasets or weights.

The COCOeval archive is maintained separately.

No retraining, inference or OOD retuning was performed
during this export.

Completeness of this experimental benchmark does not
establish production readiness.
