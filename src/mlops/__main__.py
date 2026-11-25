"""Run with the isolated MLflow Python, from the repository root."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from .history import ROOT, build_catalog


def main():
    # MLflow prints Unicode run links; Windows redirected output defaults to cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "inspect", "import-history", "verify",
                                           "inspect-b4", "import-b4", "verify-b4", "migrate-b4"))
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--output", type=Path, help="New JSON evidence file (existing files are never overwritten)")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    if args.output and args.output.exists():
        parser.error("Output already exists; select a new evidence filename")
    if args.action == "serve":
        local = ROOT / ".local/mlflow"
        local.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", "5000",
                   "--backend-store-uri", "sqlite:///" + (local / "tracking.db").as_posix(),
                   "--serve-artifacts", "--artifacts-destination", (local / "artifacts").as_uri(),
                   "--default-artifact-root", "mlflow-artifacts:/", "--workers", "1"]
        return subprocess.call(command, cwd=ROOT)
    if args.action.endswith("-b4"):
        from .b4_history import build_b4_catalog, import_b4, verify_b4
        if args.action == "inspect-b4":
            result = build_b4_catalog()
        elif args.action == "import-b4":
            result = import_b4(args.tracking_uri)
        elif args.action == "migrate-b4":
            from .migrate_b4 import migrate_b4
            result = migrate_b4(args.tracking_uri)
        else:
            result = verify_b4(args.tracking_uri)
    elif args.action == "inspect":
        result = build_catalog()
    else:
        from .tracking import import_history, register_b2, verify
        if args.action == "import-history":
            imported = import_history(args.tracking_uri)
            register_b2(args.tracking_uri, imported["runs"]["B2"])
        result = verify(args.tracking_uri)
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), **result}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    # Do not print the large provenance/metric history to the terminal.
    print(json.dumps({k: v for k, v in result.items() if k not in {"experiments", "protected_state", "source_snapshot"}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
