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
expected_protocol = "5923d827ec923f0e7a2b0902f27e5b530917da2ec9ade0ce8573068679e9dd67"
toolkits = [p.parent for p in inputs.rglob("protocol.json") if sha(p) == expected_protocol]
assert len(toolkits) == 1, "Attach exactly one extracted B4_yolo11s_toolkit.zip"
TOOLKIT = toolkits[0]
protocol = json.loads((TOOLKIT / "protocol.json").read_text())
for name, expected in protocol["toolkit_sha256"].items():
    assert Path(name).name == name and sha(TOOLKIT / name) == expected, name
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
print("No CUDA initialization and no training performed by this cell.")


# %% 4. Test PRIVATE backup before approving GPU training.
# First create the separate private dataset in Kaggle's UI, with a harmless
# README and an appropriate license, then grant this notebook a Kaggle API token.
# Never paste or print a token. No dataset is made public or auto-created here.
from kaggle_secrets import UserSecretsClient
if not os.getenv("KAGGLE_API_TOKEN") and not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
    os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
backup = b4.KaggleBackup(api, Path("/kaggle/working") / ("B4_backup_check_" + uuid.uuid4().hex), expected_protocol)
MODE = "new"  # Use "resume" ONLY when an interrupted, verified snapshot exists.
assert MODE in {"new", "resume"}
if MODE == "new":
    backup.require_fresh()  # Existing B4 checkpoint => STOP; choose controlled resume.
    backup_receipt = backup.publish(CHECK_WORK, "preflight")
    assert backup_receipt["state"] == "preflight"
    print("Private backup upload/readback SHA and ZIP CRC verified.")
else:
    backup.require_private()
    print("Resume mode: preserve the existing remote snapshot; restored weights are backed up before CUDA by cell 6.")


# %% 5. FINAL TRAINING CELL: change this flag ONLY after human validation.
# No automatic second run from zero: the runtime checks remote receipts again.
HUMAN_APPROVED_B4_TRAINING = False
assert HUMAN_APPROVED_B4_TRAINING, "Stop: human validation required before B4 GPU training"
assert MODE == "new"
WORK = Path("/kaggle/working") / ("B4_session_" + uuid.uuid4().hex)
RUN = b4.train(TOOLKIT, DATASET, PRETRAINED, WORK)
print("B4 run:", RUN)


# %% 6. ALTERNATIVE to cell 5, ONLY after a session interruption; never run both.
# Recover the last externally verified snapshot ZIP AND its matching receipt JSON.
# No raw best.pt/stripped last.pt can be used as a fresh initialization.
# Set these to the ACTUAL attached/downloaded files before executing this cell.
HUMAN_APPROVED_B4_RESUME = False
assert HUMAN_APPROVED_B4_RESUME, "Stop: choose a verified interrupted snapshot and obtain approval"
assert MODE == "resume"
RESUME_ARCHIVE = None
RESUME_RECEIPT = None
assert RESUME_ARCHIVE is not None and RESUME_RECEIPT is not None
WORK = Path("/kaggle/working") / ("B4_resume_" + uuid.uuid4().hex)
RUN = b4.train(TOOLKIT, DATASET, PRETRAINED, WORK,
               resume_archive=Path(RESUME_ARCHIVE), resume_receipt=Path(RESUME_RECEIPT))


# %% 7. AFTER training and checkpoint freezing: matched ID validation ONLY.
# No test ID, Czech or Norway evaluation is scheduled by these cells.
HUMAN_APPROVED_MATCHED_VALIDATION = False
assert HUMAN_APPROVED_MATCHED_VALIDATION
b2_candidates = [p for p in inputs.rglob("*.pt") if sha(p) == b4.B2_SHA]
assert len(b2_candidates) == 1, "Attach the verified B2 best.pt separately for matched validation"
comparison = b4.evaluate_pair(TOOLKIT, WORK, b2_candidates[0], RUN / "weights/best.pt", RUN / "validation_comparison")
print(json.dumps(comparison, indent=2))
backup.publish(RUN, "completed")  # Persist evaluation/native figures too.
print("Download the final archive reported above and keep its SHA-256.")
