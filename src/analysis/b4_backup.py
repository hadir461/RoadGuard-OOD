"""Version-pinned, fail-closed B4 transport. No Torch, credentials or GPU imports."""

import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile

NAME = "B4_yolo11s_ID_control_seed42"
BACKUP = "hadirfelli/roadguard-b4-yolo11s-backups-seed42"
FORMAT = "roadguard-rgckpt-v2"
MODEL_STATES = {"running", "interrupted", "completed", "evaluated"}
REQUIRED = {"weights/last.pt", "results.csv", "args.yaml", "status.json",
            "scientific_protocol.json", "pretrained_provenance.json"}


def strict_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("Non-finite JSON value")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def positive_version(value):
    if type(value) is not int or value < 1:
        raise ValueError("Remote dataset version must be a positive integer")
    return value


class KaggleStatusCLI:
    """Only read status through the CLI verified in the user's Kaggle notebook.

    The Python 2.2.5 installation there has dataset_status(dataset) -> str,
    unlike the source inspected for V2. Never pass format= to that method.
    """

    def __init__(self, executable=None, timeout=60):
        found = executable if executable is not None else shutil.which("kaggle")
        if not found or not Path(found).is_absolute() or not Path(found).is_file():
            raise RuntimeError("An explicit installed Kaggle CLI executable is required")
        self.executable = str(Path(found).resolve())
        self.timeout = timeout

    def status(self):
        command = [self.executable, "datasets", "status", BACKUP, "--format", "json"]
        try:
            result = subprocess.run(command, shell=False, capture_output=True, text=True,
                                    encoding="utf-8", check=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Kaggle status CLI timed out; GPU blocked") from None
        except (subprocess.CalledProcessError, OSError):
            # Do not include CLI stdout/stderr: they can contain account details.
            raise RuntimeError("Kaggle status CLI failed; GPU blocked") from None
        value = strict_json(result.stdout)
        if not isinstance(value, dict) or not isinstance(value.get("status"), str) or not value["status"]:
            raise ValueError("Invalid CLI status JSON object")
        positive_version(value.get("current_version_number"))
        return value


def api_contract(api):
    """Bind EXACT calls without making requests; reject unsupported kwargs early."""
    calls = {
        "dataset_list": ((), {"mine": True, "search": BACKUP.split("/")[1]}),
        "dataset_list_files": ((f"{BACKUP}/1",), {"page_token": None, "page_size": 100}),
        "dataset_download_file": ((f"{BACKUP}/1", "receipt.json"), {"path": "/unused", "quiet": True, "force": True}),
        "dataset_create_version": (("/unused",), {"version_notes": "B4", "quiet": True, "convert_to_csv": False, "delete_old_versions": False}),
    }
    signatures = {}
    for name, (args, kwargs) in calls.items():
        try:
            signature = inspect.signature(getattr(api, name))
            signature.bind(*args, **kwargs)
        except (AttributeError, TypeError, ValueError) as error:
            raise RuntimeError(f"Incompatible Kaggle API signature: {name}") from error
        signatures[name] = str(signature)
    return signatures


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)


def safe_member(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or p.as_posix() != name or ":" in name or "\\" in name or any(x in {".", ".."} for x in p.parts):
        raise ValueError(f"Unsafe snapshot path: {name}")
    return p


def validate_snapshot(archive, receipt):
    """Verify outer bytes AND all members; an HTTP success is never sufficient."""
    archive = Path(archive)
    if digest(archive) != receipt["archive_sha256"]:
        raise ValueError("Remote snapshot SHA differs")
    if receipt.get("experiment") != NAME or receipt.get("format") != FORMAT:
        raise ValueError("Snapshot provenance/format differs")
    with archive.open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError("Invalid ZIP signature under opaque extension")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len({n.casefold() for n in names}) or z.testzip() is not None:
            raise ValueError("Snapshot duplicate/CRC error")
        if set(names) != set(receipt["files_sha256"]) | {"snapshot_receipt.json"}:
            raise ValueError("Snapshot member set differs")
        for name in names:
            safe_member(name)
            if z.getinfo(name).is_dir() or z.getinfo(name).external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError("Snapshot directory/link forbidden")
        internal = json.loads(z.read("snapshot_receipt.json"))
        if internal != {k: v for k, v in receipt.items() if k not in {"archive", "archive_sha256", "dataset_version", "dataset_ref"}}:
            raise ValueError("Internal receipt differs")
        if receipt["state"] in MODEL_STATES and not REQUIRED <= set(names):
            raise ValueError("Required checkpoint/provenance artifact missing")
        for name, expected in receipt["files_sha256"].items():
            with z.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Snapshot member SHA differs")
    return receipt


def snapshot(run, protocol_sha, state, directory=None):
    """ZIP content transported as .rgckpt; real Kaggle readback remains mandatory.

    A terminal run has a stripped native last.pt. Archive the last raw periodic
    checkpoint as last.pt and preserve the native last as last_inference.pt.
    No native Ultralytics artifact is modified.
    """
    run = Path(run)
    files = {p.relative_to(run).as_posix(): p for p in run.rglob("*")
             if p.is_file() and p.suffix.lower() in {".pt", ".csv", ".yaml", ".json", ".txt", ".py", ".png", ".jpg"}
             and not p.name.startswith("epoch") and p.name != "snapshot_receipt.json"}
    raw_source = None
    if state in {"completed", "evaluated"}:
        status = json.loads((run / "status.json").read_text())
        raw_source = status.get("last_full_checkpoint")
        if not raw_source:
            raise ValueError("No unstripped terminal checkpoint provenance")
        safe_member(raw_source)
        source = run / raw_source
        if source.is_symlink() or not source.resolve().is_relative_to(run.resolve()):
            raise ValueError("Unsafe raw checkpoint source")
        files["weights/last_inference.pt"] = files["weights/last.pt"]
        files["weights/last.pt"] = source
    if state in MODEL_STATES and not REQUIRED <= files.keys():
        raise ValueError("Required checkpoint/provenance artifact missing")
    if any(p.is_symlink() or not p.resolve().is_relative_to(run.resolve()) for p in files.values()):
        raise ValueError("Snapshot source link/escape forbidden")
    receipt = {"format": FORMAT, "experiment": NAME, "protocol_sha256": protocol_sha,
               "state": state, "last_full_source": raw_source,
               "files_sha256": {name: digest(p) for name, p in files.items()}}
    archive = Path(directory or run.parent) / f"b4_snapshot_{uuid.uuid4().hex}.rgckpt"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr("snapshot_receipt.json", json.dumps(receipt, sort_keys=True))
    receipt = {**receipt, "archive": archive.name, "archive_sha256": digest(archive)}
    validate_snapshot(archive, receipt)
    return archive, receipt


def restore_snapshot(archive, receipt, destination, *, allow_probe=False):
    validate_snapshot(archive, receipt)
    if receipt["state"] not in ({"transport_probe"} if allow_probe else {"running", "interrupted"}):
        raise ValueError("Only an interrupted/in-progress checkpoint can resume")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p = destination / safe_member(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, p.open("xb") as target:
                shutil.copyfileobj(source, target)
    return destination if allow_probe else destination / "weights/last.pt"


class KaggleBackup:
    """Single writer, private dataset, explicit version pins (owner/slug/N in SDK).

    Only our temporary archives/readbacks are cleaned. Original checkpoints and
    ALL remote versions are retained. One confirmed local snapshot is retained;
    on failure one pending snapshot survives as well.
    """

    def __init__(self, api, work, protocol_sha, *, attempts=36, delay=5, checkpoint_validator=None, status_reader=None):
        self.api, self.work, self.protocol_sha = api, Path(work), protocol_sha
        self.attempts, self.delay = attempts, delay
        self.checkpoint_validator = checkpoint_validator
        self.status_reader = status_reader  # Explicit injection for synthetic tests only.
        self.api_signatures = api_contract(api)
        self.work.mkdir(parents=True, exist_ok=True)
        self.confirmed = None

    def require_private(self):
        matches = [d for d in self.api.dataset_list(mine=True, search=BACKUP.split("/")[1]) or [] if getattr(d, "ref", None) == BACKUP]
        if len(matches) != 1:
            raise RuntimeError("Create the distinct private B4 backup dataset first")
        flag = next((getattr(matches[0], k) for k in ("is_private", "isPrivate", "private") if hasattr(matches[0], k)), None)
        if flag is not True:
            raise RuntimeError("Cannot positively verify private=True; stop")

    def ready_version(self, expected=None):
        if expected is not None:
            positive_version(expected)
        reader = self.status_reader or KaggleStatusCLI().status
        for attempt in range(self.attempts):
            status = reader()  # CLI errors/malformed JSON fail immediately, never fabricate a version.
            if not isinstance(status, dict) or not isinstance(status.get("status"), str):
                raise ValueError("Invalid remote status object")
            number = positive_version(status.get("current_version_number"))
            if expected is not None and number > expected:
                raise ValueError("Concurrent dataset writer/version detected; stop")
            if status["status"] == "ready" and (expected is None or number == expected):
                return number
            if attempt + 1 < self.attempts:
                time.sleep(self.delay)
        raise RuntimeError("Dataset version not confirmed ready; GPU blocked")

    def files(self, version):
        positive_version(version)
        result, token = [], None
        seen_tokens = set()
        while True:
            page = self.api.dataset_list_files(f"{BACKUP}/{version}", page_token=token, page_size=100)
            result.extend(f.name for f in page.files)
            token = page.next_page_token
            if token and token in seen_tokens:
                raise RuntimeError("Repeated pagination token; historical listing incomplete")
            seen_tokens.add(token)
            if not token:
                if len(result) != len(set(result)):
                    raise ValueError("Duplicate remote names")
                return result

    def download(self, version, name, folder):
        positive_version(version)
        safe_member(name)
        # No unzip keyword: it does not exist in the user's installed Python SDK.
        self.api.dataset_download_file(f"{BACKUP}/{version}", name, path=str(folder), quiet=True, force=True)
        path = Path(folder) / name
        wrapper = path.with_name(path.name + ".zip")
        if not path.exists() and wrapper.is_file():
            # Unwrap ONLY a server-added <requested-name>.zip with ONE exact
            # member. Never extract the internal contents of the .rgckpt itself.
            with zipfile.ZipFile(wrapper) as z:
                if z.namelist() != [name] or z.testzip() is not None:
                    raise ValueError("Unexpected server download ZIP wrapper")
                info = z.getinfo(name)
                if info.external_attr >> 16 & 0o170000 == 0o120000:
                    raise ValueError("Server wrapper symbolic link forbidden")
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
        if not path.is_file():
            raise RuntimeError(f"Remote exact filename unavailable: {name}")
        return path

    def require_fresh(self):
        self.require_private()
        # Current listing is NOT historical evidence. Inaccessible old versions
        # fail closed as well; no fresh run can bypass a prior checkpoint.
        for number in range(1, self.ready_version() + 1):
            names = self.files(number)
            if any(n.lower().endswith(".pt") for n in names):
                raise RuntimeError("Existing B4 checkpoint: resume or stop, never start from zero")
            receipts = [n for n in names if n.startswith("receipt_") and n.endswith(".json")]
            with tempfile.TemporaryDirectory(dir=self.work, prefix="history_") as temporary:
                for name in receipts:
                    r = json.loads(self.download(number, name, temporary).read_text())
                    if r.get("experiment") != NAME or r.get("state") not in {"preflight", "transport_probe"} or any(n.endswith(".pt") for n in r.get("files_sha256", {})):
                        raise RuntimeError("Existing B4 training snapshot: resume or stop, never start from zero")
                # Empty initial version is allowed. Any opaque archive without
                # its receipt is ambiguous and cannot authorize a fresh run.
                if any(n.endswith((".rgckpt", ".zip")) for n in names) and not receipts:
                    raise RuntimeError("Unclassified historical archive; stop")

    def fetch(self, receipt, destination):
        if receipt.get("protocol_sha256") != self.protocol_sha or receipt.get("dataset_ref") != BACKUP:
            raise ValueError("Remote protocol/dataset differs")
        number = positive_version(receipt["dataset_version"])
        name = receipt["archive"]
        receipt_name = "receipt_" + Path(name).stem + ".json"
        names = self.files(number)
        if name not in names or receipt_name not in names:
            raise RuntimeError("Opaque archive absent or auto-extracted; GPU blocked. Use individual-file fallback after review.")
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        remote = json.loads(self.download(number, receipt_name, destination).read_text())
        if remote != receipt:
            raise ValueError("Remote receipt differs")
        archive = self.download(number, name, destination)
        validate_snapshot(archive, receipt)
        return archive

    def publish(self, run, state):
        self.require_private()
        if state in MODEL_STATES:
            if self.checkpoint_validator is None:
                raise RuntimeError("A real unstripped checkpoint validator is required")
            self.checkpoint_validator(Path(run), state)
        before = self.ready_version()
        # Pending is retained on failure. Do not keep retrying after a failure:
        # inspect/recover it rather than accumulating staging archives.
        if list(self.work.glob("pending_*.rgckpt")):
            raise RuntimeError("Pending failed backup exists; inspect it before continuing")
        # ZIP + upload staging + downloaded readback coexist. Keep safety space
        # and never delete checkpoints to make a backup fit.
        source_bytes = sum(p.stat().st_size for p in Path(run).rglob("*") if p.is_file() and not p.name.startswith("epoch"))
        if shutil.disk_usage(self.work).free < 3 * source_bytes + 256 * 1024**2:
            raise RuntimeError("Insufficient local backup staging space; keep checkpoints and stop")
        archive, receipt = snapshot(run, self.protocol_sha, state, self.work)
        pending = self.work / ("pending_" + archive.name)
        archive.rename(pending)
        receipt = {**receipt, "dataset_version": before + 1, "dataset_ref": BACKUP}
        receipt_name = "receipt_" + Path(receipt["archive"]).stem + ".json"
        write_json(pending.with_suffix(".json"), receipt)
        with tempfile.TemporaryDirectory(prefix="upload_", dir=self.work) as temporary:
            stage = Path(temporary)
            shutil.copy2(pending, stage / receipt["archive"])
            write_json(stage / receipt_name, receipt)
            write_json(stage / "dataset-metadata.json", {"id": BACKUP, "title": "RoadGuard B4 YOLO11s backups seed42"})
            response = self.api.dataset_create_version(str(stage), version_notes=f"{NAME}: {state}", quiet=True,
                                                      convert_to_csv=False, delete_old_versions=False)
            if getattr(response, "error", None):
                raise RuntimeError("Kaggle rejected backup; GPU blocked")
        self.ready_version(before + 1)
        with tempfile.TemporaryDirectory(prefix="readback_", dir=self.work) as temporary:
            self.fetch(receipt, temporary)
        # Confirmation completed: release ONLY the previous locally owned snapshot.
        if self.confirmed is not None:
            self.confirmed.unlink()
            self.confirmed.with_suffix(".json").unlink()
        confirmed = self.work / receipt["archive"]
        pending.rename(confirmed)
        pending.with_suffix(".json").rename(confirmed.with_suffix(".json"))
        self.confirmed = confirmed
        return receipt


def transport_probe(backup, work):
    """REAL API when called in Kaggle. Two versions, then retrieve the older one.

    No model/checkpoint is fabricated and no YOLO.train is imported or called.
    """
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    receipts = []
    for i in (1, 2):
        run = work / f"probe_{i}"
        run.mkdir()
        (run / "probe.txt").write_text(f"B4 transport probe {i}\n", encoding="utf-8")
        write_json(run / "status.json", {"state": "transport_probe", "training_started": False})
        receipts.append(backup.publish(run, "transport_probe"))
    for i, receipt in enumerate(receipts, 1):
        archive = backup.fetch(receipt, work / f"download_{i}")
        restored = restore_snapshot(archive, receipt, work / f"restored_{i}", allow_probe=True)
        if (restored / "probe.txt").read_text() != f"B4 transport probe {i}\n":
            raise ValueError("Probe restored content differs")
    proof = {"protocol_sha256": backup.protocol_sha, "transport_module_sha256": digest(__file__),
             "receipts": receipts, "old_version_restored_after_new": True, "training_started": False}
    write_json(work / "transport_proof.json", proof)
    return work / "transport_proof.json"


def verify_transport_proof(backup, proof_path):
    proof = json.loads(Path(proof_path).read_text())
    if proof.get("protocol_sha256") != backup.protocol_sha or proof.get("transport_module_sha256") != digest(__file__) or proof.get("old_version_restored_after_new") is not True:
        raise ValueError("Real Kaggle transport proof missing or stale")
    receipts = proof["receipts"]
    if len(receipts) != 2 or receipts[1]["dataset_version"] != receipts[0]["dataset_version"] + 1:
        raise ValueError("Two successive dataset versions required")
    for receipt in receipts:
        if receipt["state"] != "transport_probe":
            raise ValueError("Not a transport probe")
        with tempfile.TemporaryDirectory(dir=backup.work, prefix="proof_") as temporary:
            backup.fetch(receipt, temporary)
    return proof
