"""Portable display metadata for the generated scientific snapshot.

Archived evidence and its digests stay unchanged. Personal/repository paths
become relative POSIX paths or external artifact identifiers. Other historical
archive locations remain intact. This module does not open or move any file.
"""

import json
from pathlib import PurePosixPath, PureWindowsPath
import sys


def portable_snapshot(value):
    """Normalize personal/repository metadata without rewriting archive inputs."""
    if isinstance(value, dict):
        return {key: portable_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_snapshot(item) for item in value]
    if not isinstance(value, str):
        return value

    normalized = value.replace("\\", "/")
    windows_absolute = PureWindowsPath(value).is_absolute()
    personal_posix = normalized.startswith(("/home/", "/Users/"))
    if not windows_absolute and not personal_posix:
        return value

    parts = normalized.split("/")
    personal_windows = windows_absolute and normalized[2:].casefold().startswith("/users/")
    repository_path = any(part.casefold() == "roadguard-ood" for part in parts)
    if not personal_windows and not personal_posix and not repository_path:
        return value
    for index, part in enumerate(parts):
        if part.casefold() == "roadguard-ood":
            relative = parts[index + 1:]
            if ".." in relative:
                raise ValueError("Snapshot path escapes the archived repository")
            return PurePosixPath(*relative).as_posix()

    return "external-artifact:" + PurePosixPath(normalized).name


if __name__ == "__main__":
    json.dump(portable_snapshot(json.load(sys.stdin)), sys.stdout,
              ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")
