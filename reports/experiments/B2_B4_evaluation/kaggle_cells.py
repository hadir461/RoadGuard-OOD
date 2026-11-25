# Each # %% block is one notebook cell, in order. PREPARATION ONLY by Codex.
# Attach TWO PRIVATE inputs: the existing roadguard_tests_v1 package and the
# new B2_B4_evaluation_toolkit.zip (includes both pinned best.pt checkpoints).

# %% 1. Environment and exact portable toolkit. No model is loaded.
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import os
import sys

assert os.name != "nt" and Path("/kaggle/input").is_dir(), "Kaggle notebook required"
assert version("ultralytics") == "8.4.211", "Use the frozen Ultralytics version in Kaggle only"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

EXPECTED_PROTOCOL_SHA = "922246d08005fb1bddaaadf4c742d8549cca93d0ffc18a8ec4e2f5098dcd6900"
INPUTS = Path("/kaggle/input")
print("Actual attached inputs:", [str(p) for p in INPUTS.iterdir()])
candidates = [p.parent for p in INPUTS.rglob("comparison_protocol.json") if sha(p) == EXPECTED_PROTOCOL_SHA]
assert len(candidates) == 1, "Attach exactly one matching B2/B4 evaluation toolkit"
TOOLKIT = candidates[0]
for name in ("compare_b2_b4", "e4_validate", "kaggle_test_runtime"):
    assert name not in sys.modules, "Restart kernel to avoid importing a stale helper"
sys.path.insert(0, str(TOOLKIT))
import compare_b2_b4 as paired
protocol = paired.load_protocol(TOOLKIT)
CHECKPOINTS = {m: TOOLKIT / f"weights/{m}_best.pt" for m in ("B2", "B4")}
print("Verified fixed model hashes:", protocol["checkpoints"])
print("No training, evaluation or CUDA initialization performed by this cell.")

# %% 2. Discover and verify the exact 1582-image ID test. No inference.
DATASET_OVERRIDE = None  # Optional ACTUAL read-only root with images/test_id and labels/test_id.
EXPECTED_PACKAGE_MANIFEST = "7d2d65b11bccf6e7858245580d27e90067e0a2de0da4335fdd948acf30dc4d6b"
roots = [p.parent for p in INPUTS.rglob("manifest.csv") if sha(p) == EXPECTED_PACKAGE_MANIFEST]
if DATASET_OVERRIDE is None:
    assert len(roots) == 1, f"Attach ONE existing test package or set an explicit actual root: {roots}"
    DATASET = roots[0]
else:
    DATASET = Path(DATASET_OVERRIDE)
    assert DATASET.resolve().is_relative_to(INPUTS)
_, _, stats = paired.verify(TOOLKIT, DATASET, CHECKPOINTS, "test_id")
assert stats == paired.EXPECTED["test_id"]
print("Read-only ID test integrity:", json.dumps(stats, indent=2))
print("B4 provenance discrepancy: archive says best epoch 49; actual CSV maximum 0.22894 is epoch 48.")
print("Pinned B4 best.pt is immutable; its native class/architecture/version/metric metadata will be checked before evaluation.")

# %% 3. GPU information only; no YOLO model call.
import torch
import subprocess
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda, "cuDNN:", torch.backends.cudnn.version())
assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
print("GPU 0:", torch.cuda.get_device_properties(0))
subprocess.run(["nvidia-smi"], check=True, timeout=30)
# Check that no other workload is using GPU 0. Both evaluations use this device,
# FP32, batch=16 and one process. No local Windows PyTorch installation is needed.

# %% 4. Paired TEST ID evaluation -- DISABLED until explicit human approval.
# Approval includes acknowledgement of the epoch-48/49 provenance discrepancy.
# Stop on a mismatch; never select another checkpoint using the test scores.
APPROVE_ID_EVALUATION = False
assert APPROVE_ID_EVALUATION, "Review the provenance/preflight, then obtain explicit GO"
ID_OUTPUT = Path("/kaggle/working/B2_B4_test_id_comparison")
COMPARISON_ID = paired.run_pair(TOOLKIT, DATASET, CHECKPOINTS, ID_OUTPUT, split="test_id", approved=True)
print(json.dumps(COMPARISON_ID, indent=2))

# %% 5. Save complete native ID outputs, never overwrite an archive.
import zipfile
from IPython.display import FileLink, display

def result_zip(folder, archive):
    folder, archive = Path(folder), Path(archive)
    assert folder.is_dir() and not archive.exists()
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                z.write(file, folder.name + "/" + file.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    print("Result ZIP SHA256:", sha(archive))
    display(FileLink(str(archive)))

assert COMPARISON_ID["complete"] and COMPARISON_ID["split"] == "test_id"
result_zip(ID_OUTPUT, Path("/kaggle/working/B2_B4_test_id_results.zip"))

# %% 6. SEPARATE Czech diagnostic preflight -- no inference, no parameter changes.
assert paired.check_id_evidence(TOOLKIT, ID_OUTPUT)["complete"]
_, _, ood_stats = paired.verify(TOOLKIT, DATASET, CHECKPOINTS, "test_ood")
print("Czech diagnostic cohort:", json.dumps(ood_stats, indent=2))
print("Same fixed evaluation parameters for BOTH models; Czech never promotes a model.")

# %% 7. Optional POST-HOC Czech pair -- independently DISABLED.
APPROVE_CZECH_DIAGNOSTIC = False
assert APPROVE_CZECH_DIAGNOSTIC, "Explicit approval for diagnostic evaluation only"
OOD_OUTPUT = Path("/kaggle/working/B2_B4_Czech_diagnostic")
COMPARISON_OOD = paired.run_pair(TOOLKIT, DATASET, CHECKPOINTS, OOD_OUTPUT,
                               split="test_ood", approved=True, id_evidence=ID_OUTPUT)
print(json.dumps(COMPARISON_OOD, indent=2))
result_zip(OOD_OUTPUT, Path("/kaggle/working/B2_B4_Czech_diagnostic_results.zip"))
# No training, registry promotion, API replacement or threshold search is scheduled.
