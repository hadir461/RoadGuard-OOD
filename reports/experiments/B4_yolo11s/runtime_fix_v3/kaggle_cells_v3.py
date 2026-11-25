# Copy each # %% section to ONE separate Kaggle notebook cell, in this order.
# Prepared locally only. No upload or training has been executed by Codex.

# %% 1. Verify NEW V3 toolkit, environment and bundled offline contract tests.
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import uuid

assert os.name != "nt" and Path("/kaggle/input").is_dir(), "Kaggle notebook required"
for package, expected in (("ultralytics", "8.4.211"), ("kaggle", "2.2.5")):
    assert importlib.metadata.version(package) == expected, f"Environment mismatch: {package}"

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

EXPECTED_PROTOCOL = "c5dd6dca265b1f038d1e0dbab6004ed5640d54c9a733fa551597c84d06e3bcdb"
INPUTS = Path("/kaggle/input")
print("Real input mounts:", [str(p) for p in INPUTS.iterdir()])
candidates = [p.parent for p in INPUTS.rglob("protocol.json") if sha(p) == EXPECTED_PROTOCOL]
assert len(candidates) == 1, "Attach exactly one V3 toolkit version; V2 is rejected"
TOOLKIT = candidates[0]
protocol = json.loads((TOOLKIT / "protocol.json").read_text())
assert protocol["runtime_revision"] == "kaggle-225-cli-v3"
for name, expected in protocol["toolkit_sha256"].items():
    assert Path(name).name == name and sha(TOOLKIT / name) == expected, name
for name in ("b4_runtime", "b4_backup", "e4_validate", "kaggle_b3_inputs", "kaggle_test_runtime"):
    assert name not in sys.modules, "Restart the kernel: an older toolkit may be cached"
sys.path.insert(0, str(TOOLKIT))
import b4_runtime as b4
import b4_backup as transport
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(TOOLKIT),
                "-p", "test_b4_kaggle_v3.py", "-v"], cwd=str(TOOLKIT), check=True, timeout=120)
print("V3 SHA and OFFLINE synthetic contract tests verified. No remote requests yet.")

# %% 2. READ ONLY: actual CLI status, privacy, signatures and ALL historical versions.
from kaggle_secrets import UserSecretsClient
if not os.getenv("KAGGLE_API_TOKEN") and not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
    os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
cli = transport.KaggleStatusCLI()  # Resolves the absolute installed executable.
print("Explicit CLI executable:", cli.executable)
if "B4_V3_SESSION" not in globals():
    B4_V3_SESSION = Path("/kaggle/working") / ("B4_V3_" + uuid.uuid4().hex)
    B4_V3_SESSION.mkdir(exist_ok=False)
backup = b4.KaggleBackup(api, B4_V3_SESSION / "backup", EXPECTED_PROTOCOL)
backup.require_private()
CURRENT_VERSION = backup.ready_version()
print("Remote status: ready; current version:", CURRENT_VERSION)
print("Bound Python API calls:", json.dumps(backup.api_signatures, indent=2))
history = {}
for number in range(1, CURRENT_VERSION + 1):
    history[str(number)] = backup.files(number)
    print("Historical version", number, history[str(number)])
backup.require_fresh()  # Downloads receipts; never creates/deletes a remote version.
audit = {"dataset": b4.BACKUP, "current_version": CURRENT_VERSION, "private": True,
         "CLI_executable": cli.executable, "api_signatures": backup.api_signatures,
         "historical_files": history, "remote_write_performed": False}
AUDIT = B4_V3_SESSION / ("read_only_audit_" + uuid.uuid4().hex + ".json")
b4.write_json(AUDIT, audit)
print("Read-only audit:", AUDIT)

# %% 3. Run transport_probe ONCE: publishes TWO tiny private probe versions.
# This is the FIRST remote write. No weights, images or YOLO.train are involved.
# If this cell fails midway, preserve its folder and versions; inspect before retrying.
PROBE_WORK = B4_V3_SESSION / "transport_probe"
assert not PROBE_WORK.exists(), "Probe already attempted in this session; do not upload it again"
PROOF = b4.transport_probe(backup, PROBE_WORK)
print("Two-version probe finished:", PROOF)

# %% 4. Explicitly restore the FIRST published probe AFTER the second version.
probe = json.loads(PROOF.read_text())
FIRST, SECOND = probe["receipts"]
assert FIRST["dataset_version"] < SECOND["dataset_version"] <= backup.ready_version()
assert FIRST["archive"] in backup.files(FIRST["dataset_version"])
RESTORED_FIRST = B4_V3_SESSION / "first_probe_restored_explicitly"
assert not RESTORED_FIRST.exists()
first_archive = backup.fetch(FIRST, B4_V3_SESSION / "first_probe_download")
b4.restore_snapshot(first_archive, FIRST, RESTORED_FIRST, allow_probe=True)
assert (RESTORED_FIRST / "probe.txt").read_text() == "B4 transport probe 1\n"
print("Old version restored and SHA/ZIP/CRC/member hashes verified:", FIRST["dataset_version"])

# %% 5. Verify transport_proof.json against the new code and BOTH remote versions.
proof = b4.verify_transport_proof(backup, PROOF)
assert proof["protocol_sha256"] == EXPECTED_PROTOCOL
assert proof["transport_module_sha256"] == sha(TOOLKIT / "b4_backup.py")
assert proof["old_version_restored_after_new"] is True
assert proof["training_started"] is False
print(json.dumps(proof, indent=2))
print("No training authorized. Preserve this proof and the read-only audit.")

# %% 6. Verify REAL dataset/weights and prepare inputs; NO new split/copy/training.
roots = [p.parent for p in INPUTS.rglob("manifest.csv") if sha(p) in protocol["allowed_dataset_manifests"]]
assert len(roots) == 1, f"Attach ONE existing B2 or B3 train/val package: {roots}"
DATASET = roots[0]
PRETRAINED_OVERRIDE = None  # Set ONLY to an actual existing official yolo11s.pt if needed.
weights = list(INPUTS.rglob("yolo11s.pt"))
for p in (Path("/kaggle/working/yolo11s.pt"), Path("/kaggle/working/B4_official_pretrained/yolo11s.pt")):
    if p.is_file():
        weights.append(p)
if PRETRAINED_OVERRIDE is not None:
    weights = [Path(PRETRAINED_OVERRIDE)]
weights = [p for p in weights if p.is_file() and sha(p) == b4.S_SHA]
assert len(weights) == 1, "Select exactly one existing official YOLO11s weight with the frozen SHA"
PRETRAINED = weights[0]
CHECK_WORK = B4_V3_SESSION / "input_preflight"
args = b4.prepare_inputs(TOOLKIT, DATASET, PRETRAINED, CHECK_WORK)
preflight = json.loads((CHECK_WORK / "preflight.json").read_text())
assert preflight["stats"]["countries"] == b4.COUNTRIES
assert preflight["stats"]["assets_sha_verified"] == 28512
assert preflight["stats"]["splits"]["train_id"]["images"] == 12673
assert preflight["stats"]["splits"]["val_id"]["images"] == 1583
assert args["batch"] == 16 and args["imgsz"] == 640 and args["epochs"] == 50
assert args["optimizer"] == "AdamW" and args["lr0"] == 0.001 and args["seed"] == 42
assert args["exist_ok"] is False
from ultralytics.cfg import get_save_dir
expected_run = (CHECK_WORK / "runs" / b4.NAME).resolve()
expected_run.mkdir(parents=True, exist_ok=False)
assert get_save_dir(SimpleNamespace(**args)) == expected_run
print(json.dumps(preflight, indent=2))
print("Real save_dir confirmed:", expected_run)
print("STOP: await explicit GO. All dataset/model inputs remain unchanged.")

# %% 7. FINAL TRAINING CELL, disabled until an explicit human GO.
B4_GO = False
assert B4_GO, "Human GO required after successful cells 1-6"
WORK = B4_V3_SESSION / "training"
assert not WORK.exists(), "Never overwrite or restart an existing run"
RUN = b4.train(TOOLKIT, DATASET, PRETRAINED, WORK, transport_proof=PROOF)
print("Actual guarded B4 run:", RUN)
