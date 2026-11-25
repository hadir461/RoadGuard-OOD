# Copy each # %% section into a separate Kaggle Notebook cell, in order.
# Preparation only: no section has been executed on Kaggle by Codex.

# %% 1. Kaggle environment only (never run/install on the Windows API server).
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import uuid

assert os.name != "nt" and Path("/kaggle/input").is_dir(), "Kaggle Notebook required"
for package, expected in (("ultralytics", "8.4.211"), ("kaggle", "2.2.5")):
    try:
        installed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != expected:
        assert package not in sys.modules, "Restart the kernel before changing an imported package"
        subprocess.run([sys.executable, "-m", "pip", "install", f"{package}=={expected}"], check=True)
    assert importlib.metadata.version(package) == expected


# %% 2. Discover and authenticate the small toolkit and existing data inputs.
def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


inputs = Path("/kaggle/input")
print("Actual input mounts:", [str(p) for p in inputs.iterdir()])
expected_protocol = "de6bd280fc03bb0a18c10e803d40d3518759337c801304fff64f6dd4b2bea8d2"
toolkits = [p.parent for p in inputs.rglob("protocol.json") if sha(p) == expected_protocol]
assert len(toolkits) == 1, "Attach exactly one NEW extracted B4_yolo11s_toolkit_v2.zip"
TOOLKIT = toolkits[0]
protocol = json.loads((TOOLKIT / "protocol.json").read_text())
for name, expected in protocol["toolkit_sha256"].items():
    assert Path(name).name == name and sha(TOOLKIT / name) == expected, name
for module in ("b4_runtime", "b4_backup", "e4_validate", "kaggle_b3_inputs", "kaggle_test_runtime"):
    assert module not in sys.modules, "Restart the kernel: never reuse the imported old toolkit"
sys.path.insert(0, str(TOOLKIT))
import b4_runtime as b4

roots = [p.parent for p in inputs.rglob("manifest.csv") if sha(p) in protocol["allowed_dataset_manifests"]]
assert len(roots) == 1, f"Attach ONE existing B2 or B3 train/val package; candidates={roots}"
DATASET = roots[0]
print("Verified manifest candidate:", DATASET)


# %% 3. Pretrained source: attach yolo11s.pt, or explicitly choose this download.
# This optional download is 19,313,732 bytes; no model inference/training.
DOWNLOAD_OFFICIAL_PRETRAINED = False
downloaded_weight = Path("/kaggle/working/B4_official_pretrained/yolo11s.pt")
if DOWNLOAD_OFFICIAL_PRETRAINED:
    import urllib.request
    assert not downloaded_weight.exists(), "Do not overwrite an existing weight"
    downloaded_weight.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt", downloaded_weight
    )
weights = list(inputs.rglob("yolo11s.pt"))
if downloaded_weight.is_file():
    weights.append(downloaded_weight)
weights = [p for p in weights if sha(p) == b4.S_SHA]
assert len(weights) == 1, "Attach/download exactly one official yolo11s.pt with the frozen SHA"
PRETRAINED = weights[0]
CHECK_WORK = Path("/kaggle/working") / ("B4_precheck_" + uuid.uuid4().hex)
args = b4.prepare_inputs(TOOLKIT, DATASET, PRETRAINED, CHECK_WORK)
print("Preflight only:", json.loads((CHECK_WORK / "preflight.json").read_text()))
assert sum(b4.COUNTRIES["train_id"].values()) == 12673
assert sum(b4.COUNTRIES["val_id"].values()) == 1583
assert args["batch"] == 16 and args["imgsz"] == 640 and args["epochs"] == 50
assert args["save_dir"] == str((CHECK_WORK / "runs" / b4.NAME).resolve())
assert args["exist_ok"] is False
from types import SimpleNamespace
from ultralytics.cfg import get_save_dir
expected_run = Path(args["save_dir"])
expected_run.mkdir(parents=True, exist_ok=False)
assert get_save_dir(SimpleNamespace(**args)) == expected_run.resolve()
# This precheck directory is never passed to train(); train reserves a NEW run.
print("Actual Ultralytics 8.4.211 save_dir:", expected_run)
print("Real input SHA/labels verified in this Kaggle session; NO model training.")

# %% 4. REAL transport test: TWO new private versions, old version restored last.
# This uploads only tiny synthetic probe files, never a checkpoint or an image.
# Keep Internet enabled and grant the API secret to this notebook. Never print it.
from kaggle_secrets import UserSecretsClient
if not os.getenv("KAGGLE_API_TOKEN") and not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
    os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
backup = b4.KaggleBackup(api, Path("/kaggle/working") / ("B4_transport_backup_" + uuid.uuid4().hex), expected_protocol)
MODE = "new"  # After a real interruption, use "resume" and cell 6 instead of 5.
assert MODE in {"new", "resume"}
backup.require_private()
if MODE == "new":
    backup.require_fresh()  # Scans ALL versions, including old unzipped snapshots.
PROOF = b4.transport_probe(backup, Path("/kaggle/working") / ("B4_transport_probe_" + uuid.uuid4().hex))
proof = b4.verify_transport_proof(backup, PROOF)
for receipt in proof["receipts"]:
    assert receipt["archive"] in backup.files(receipt["dataset_version"])
    print("VERIFIED:", receipt["dataset_ref"], receipt["dataset_version"], receipt["archive"], receipt["archive_sha256"])
print("Old snapshot restored AFTER the second version:", proof["old_version_restored_after_new"])
print("Transport proof:", PROOF)
print("STOP for human review. NO YOLO.train() has been called.")

# %% 5. FINAL TRAINING CELL -- disabled. Execute ONLY after human validation.
# This cell is prepared, NOT executed by Codex. A failed backup stops the run.
HUMAN_APPROVED_B4_TRAINING = False
assert HUMAN_APPROVED_B4_TRAINING, "Stop: review input preflight and real two-version proof first"
assert MODE == "new"
WORK = Path("/kaggle/working") / ("B4_session_" + uuid.uuid4().hex)
RUN = b4.train(TOOLKIT, DATASET, PRETRAINED, WORK, transport_proof=PROOF)
print("Actual B4 run:", RUN)

# %% 6. ALTERNATIVE resume cell; never execute both 5 and 6 for the same run.
# Find receipts across immutable versions, not only in the latest listing.
HUMAN_APPROVED_B4_RESUME = False
assert HUMAN_APPROVED_B4_RESUME, "Stop: select a verified running/interrupted receipt"
assert MODE == "resume"
SOURCE_VERSION = None  # Actual integer version from the logged verified receipt.
RECEIPT_NAME = None    # Actual root receipt_b4_snapshot_<id>.json.
assert isinstance(SOURCE_VERSION, int) and isinstance(RECEIPT_NAME, str)
RESTORE_FILES = Path("/kaggle/working") / ("B4_resume_download_" + uuid.uuid4().hex)
RESTORE_FILES.mkdir(exist_ok=False)
receipt_path = backup.download(SOURCE_VERSION, RECEIPT_NAME, RESTORE_FILES)
resume_receipt = json.loads(receipt_path.read_text())
assert resume_receipt["dataset_version"] == SOURCE_VERSION
assert resume_receipt["state"] in {"running", "interrupted"}
resume_archive = backup.fetch(resume_receipt, RESTORE_FILES)
WORK = Path("/kaggle/working") / ("B4_resume_" + uuid.uuid4().hex)
RUN = b4.train(TOOLKIT, DATASET, PRETRAINED, WORK, resume_archive=resume_archive,
               resume_receipt=receipt_path, transport_proof=PROOF)

# No evaluation/test/registry action is scheduled by this correction notebook.


