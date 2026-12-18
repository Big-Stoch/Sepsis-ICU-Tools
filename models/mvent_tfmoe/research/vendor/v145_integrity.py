"""Immutable artifacts and identity checks used by every V145 entry point."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

IDENTITY = ("row_id", "patient_key", "episode_key", "physical_unit_id",
            "cutoff_min", "current_state", "outer_fold")

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path, value):
    # Exclusive creation: an interrupted or completed attempt is never overwritten.
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path

def verify_seal(folder, name, expected=None, required=()):
    folder = Path(folder).resolve()
    manifest = folder / name
    if expected is not None and sha(manifest) != expected:
        raise ValueError("Unpinned seal: " + str(manifest))
    obj = read_json(manifest)
    if not isinstance(obj.get("files"), dict) or not obj["files"]:
        raise ValueError("Empty/invalid file seal")
    if not set(required).issubset(obj["files"]):
        raise ValueError("Required member not bound by seal")
    for rel, digest in obj["files"].items():
        p = (folder / rel).resolve()
        if not p.is_relative_to(folder) or p == manifest:
            raise ValueError("Unsafe seal member: " + rel)
        if sha(p) != digest:
            raise ValueError("Content drift: " + str(p))
    return obj

def seal(folder, name, metadata=None):
    folder = Path(folder)
    files = {p.relative_to(folder).as_posix(): sha(p)
             for p in sorted(folder.rglob("*")) if p.is_file()
             and "__pycache__" not in p.parts and p.name != name}
    write_json(folder / name, {"files": files, **(metadata or {})})
    return sha(folder / name)

def align_identity(frame, other):
    if not frame.row_id.is_unique or not other.row_id.is_unique:
        raise ValueError("Duplicate row identity")
    if set(frame.row_id) != set(other.row_id):
        raise ValueError("Different row universe")
    other = other.set_index("row_id").loc[frame.row_id].reset_index()
    for key in IDENTITY:
        if key not in frame or key not in other:
            raise ValueError("Missing identity field: " + key)
        a, b = frame[key].reset_index(drop=True), other[key].reset_index(drop=True)
        if a.isna().any() or b.isna().any():
            raise ValueError("Unknown identity field: " + key)
        same = np.array_equal(a.to_numpy(float), b.to_numpy(float)) if key == "cutoff_min" else a.astype(str).equals(b.astype(str))
        if not same:
            raise ValueError("Identity differs: " + key)
    return other

def require_source(database):
    if database != "mimic":
        raise ValueError("Fitting/calibration permitted on MIMIC only")
