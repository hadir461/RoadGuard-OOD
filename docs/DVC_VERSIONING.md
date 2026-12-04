# RoadGuard-OOD - Data and Model Versioning

## 1. Purpose

RoadGuard-OOD uses Git and DVC to ensure traceability,
data versioning and artifact reproducibility.

GitHub repository:
https://github.com/hadir461/RoadGuard-OOD

The scientific baseline is identified by the Git tag
`v1.0-dl-baseline`.

## 2. Storage architecture

Git and GitHub store:

- Source code.
- Tests and documentation.
- Public configuration files.
- DVC metadata and pointers.
- Python dependency specifications.

DVC and Google Drive store:

- Raw datasets.
- Prepared datasets.
- Trained model checkpoints.
- ONNX deployment artifacts.

The configured DVC remote is `roadguard_remote`.

Google Drive access is restricted to authorized users.
The remote folder structure is managed automatically by DVC.

## 3. Versioned datasets

| Dataset | Files |
|---|---:|
| RDD2022 | 46036 |
| roadguard_v1 | 37336 |
| roadguard_b0_5k | 13174 |
| roadguard_b2_fulltrain | 28519 |
| roadguard_b3_china_no_repair_v1 | 32024 |
| roadguard_b5_us_v1 | 9607 |
| roadguard_b5_norway_dev_v1 | 3201 |
| roadguard_tests_v1 | 8828 |

Eight datasets are versioned.

The existing training and evaluation partitions were not
modified during DVC integration.

## 4. Versioned model artifacts

Seven independently trained model configurations:

| Model | Architecture | Checkpoint |
|---|---|---|
| B0 | YOLO11n | B0_best.pt |
| B1 | YOLO11n | B1_best.pt |
| B2 | YOLO11n | B2_best.pt |
| B3 | YOLO11n | B3_best.pt |
| B4 | YOLO11s | B4_best.pt |
| B5_Control | YOLO11s | B5_Control_best.pt |
| B5_DG | YOLO11s | B5_DG_best.pt |

Two ONNX deployment exports:

- B2_best.onnx: rollback model.
- B5_DG_best.onnx: champion model.

The ONNX exports are conversions of existing trained
models, not additional trained models.

Total:

- 7 trained models.
- 9 model artifacts.
- 8 datasets.
- 17 DVC pointers.

## 5. Validated environment

- Operating system: Windows 11.
- Python: 3.13.13.
- DVC: 3.67.1.
- dvc-gdrive: 3.0.1.
- PyDrive2: 1.21.2.
- pyOpenSSL: 24.2.1.
- cryptography: 43.0.3.

Dependency files:

- requirements-dvc.txt
- requirements-dvc.lock.txt

The lock contains 115 packages captured from the
working DVC environment.

The compatibility pins were selected to resolve
dependency conflicts in the academic environment.

They are not a production security certification.

The Windows lock requires adaptation for Linux.
A fresh installation from the lock remains to be tested.

## 6. Installation on Windows

Clone the repository after publication of the DVC metadata:

```powershell
git clone https://github.com/hadir461/RoadGuard-OOD.git
cd RoadGuard-OOD
py -3.13 -m venv .venv-dvc
$pythonDVC = (Resolve-Path ".\.venv-dvc\Scripts\python.exe").Path
& $pythonDVC -m pip install -r requirements-dvc.lock.txt
& $pythonDVC -m pip check
& $pythonDVC -m dvc version
```

Use Python 3.13.13 to reproduce the validated environment
as closely as possible.

## 7. Authentication

The public DVC configuration is stored in:

`.dvc/config`

Private authentication settings are stored locally in:

`.dvc/config.local`

Before accessing Google Drive, each collaborator must:

1. Obtain authorized access to the remote folder.
2. Configure the required Google OAuth desktop client.
3. Be authorized as an OAuth test user when applicable.
4. Configure the credentials locally.
5. Complete Google authentication.

OAuth credentials and access tokens must never be committed
to Git or included in public documentation.

Verify that the local configuration is ignored:

```powershell
git check-ignore -v .dvc/config.local
```

Google OAuth testing credentials may require renewed
authentication.

Collaborator access must be validated separately.

## 8. DVC operations

Inspect the configured remote:

```powershell
& $pythonDVC -m dvc remote list
```

Verify local resources:

```powershell
& $pythonDVC -m dvc status
```

Verify remote synchronization:

```powershell
& $pythonDVC -m dvc status -c -r roadguard_remote
```

Restore the versioned resources:

```powershell
& $pythonDVC -m dvc pull -r roadguard_remote -j 4
```

Restore only the champion ONNX artifact:

```powershell
& $pythonDVC -m dvc pull -r roadguard_remote -j 4 artifacts/roadguard_B5_DG_onnx/B5_DG_best.onnx.dvc
```

Restore only the representative Norway DEV dataset:

```powershell
& $pythonDVC -m dvc pull -r roadguard_remote -j 4 data/processed/roadguard_b5_norway_dev_v1.dvc
```

Authorized maintainers can publish versioned resources:

```powershell
& $pythonDVC -m dvc push -r roadguard_remote -j 4
```

Do not manually rename or reorganize the remote objects.

## 9. Remote publication evidence

Validation date: 2026-12-04.

All eight datasets and nine model artifacts were
successfully synchronized with Google Drive.

Local cache inventory:

- 71803 DVC objects.
- Approximately 3.732 GiB.

The raw dataset contains 46036 files.

Its DVC directory hash is:

`12b0406c6399e6ea1d4bb7b6ac41fc77.dir`

The raw dataset transfer was interrupted by a network
resolution error.

After network diagnostics, the transfer was resumed.

The resumed operation uploaded 882 remaining objects.

The seven prepared datasets required 25757 additional
objects to be uploaded.

This demonstrates content deduplication and resumable
publication of missing DVC objects.

Final synchronization result:

```text
Cache and remote 'roadguard_remote' are in sync.
Data and pipelines are up to date.
```

## 10. Independent restoration evidence

A separate Git and DVC repository was initialized with
an independent, initially empty cache.

Only the 17 DVC pointers and the necessary configuration
were copied before restoration.

No original model weights or dataset contents were copied
into the validation workspace.

The existing authorized OAuth configuration was reused.

### Model artifact restoration

- Expected artifacts: 9.
- Downloaded artifacts: 9.
- Restored artifacts: 9.
- Total size: 128091163 bytes.
- Historical SHA-256 matches: 9.
- Final integrity failures: 0.

The historical references were obtained from the
pre-publication model inventory.

An initial B3 reference transcription error was diagnosed
and resolved using the original historical CSV report.

No model corruption was detected.

### Norway DEV dataset restoration

Dataset:

`roadguard_b5_norway_dev_v1`

Directory hash:

`6f86a6137132293466c82a8f910d5850.dir`

Results:

| Check | Result |
|---|---:|
| Images | 1600 |
| Annotation files | 1600 |
| YAML files | 1 |
| Total restored files | 3201 |
| Fetched DVC objects | 2174 |
| Restored bytes | 1736381633 |
| Relative path differences | 0 |
| SHA-256 and size matches | 3201 |
| Integrity failures | 0 |

The restored files were compared against the original
local dataset using relative paths, sizes and SHA-256.

### Overall restoration result

- Restored and verified files: 3210.
- Final integrity failures: 0.
- Verdict for the tested scope: PASS.

### Fresh GitHub clone validation

Validation date: 2026-12-04.

Published commit:

`b07ab6427bdfd7f3927e221d2a6ba8371d302999`

| Check | Result |
|---|---:|
| GitHub files checked out | 2070 |
| DVC pointers recovered | 17 |
| Initial DVC cache files | 0 |
| Champion ONNX fetched | 1 |
| Champion ONNX restored | 1 |
| SHA-256 match | PASS |
| Targeted DVC status | Up to date |
| Git working tree | Clean |

Champion SHA-256:

`3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a`

Overall verdict: PASS.

The existing Python environment and authorized OAuth
configuration were reused. This test does not establish
fresh environment installation or separate collaborator access.

## 11. Security rules

Never commit:

- OAuth credentials.
- Access and refresh tokens.
- .dvc/config.local.
- .dvc/cache.
- Python virtual environments.
- Raw dataset contents.
- Prepared dataset contents.
- PT and ONNX binary weights.

Use explicit Git staging instead of `git add .`.

## 12. Validation scope and limitations

All eight datasets and nine model artifacts have been
synchronized with the remote.

Independent restoration was tested for:

- All nine model artifacts.
- All 3201 files of the Norway DEV dataset.

The other seven datasets were not independently restored.

The Norway DEV integrity test compares the restored
dataset with the current original dataset, rather than
an independent historical SHA-256 manifest.

Targeted restoration from a fresh GitHub clone was
successfully validated on 2026-12-04.

This test covered the champion ONNX artifact only.

Separate collaborator authentication remains to be tested.

OAuth credential rotation must be confirmed.

Google Drive performance depends on network stability,
API limits and the number of individual objects.

Data and model versioning does not yet constitute a
complete automated training pipeline.

The DVC training pipeline, orchestration, CI/CD/CT and
continuous monitoring are separate implementation stages.
