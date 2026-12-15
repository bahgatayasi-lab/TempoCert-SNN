"""Verify the public file manifest, frozen confirmation source, and recorded counts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(path):
    entries = read_json(path)
    base = path.parent.resolve()
    for name, expected in entries.items():
        target = (base / name).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Invalid manifest path: {name}")
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {target.relative_to(ROOT)}")
    return len(entries)


def main():
    files_checked = check_manifest(ROOT / "ARTIFACT_SHA256.json")
    for manifest in (ROOT / "experiments").rglob("SOURCE_SHA256.json"):
        check_manifest(manifest)

    fresh = read_json(ROOT / "paper_assets" / "Figure_Data.json")["fresh"]
    methods = ("box", "transport", "R0", "R1", "R2")
    counts = [fresh["methods"][method]["certificates"] for method in methods]
    if counts != [5, 6, 10, 10, 13] or fresh["exact_schedules"] != 4353:
        raise ValueError("The recorded fresh-confirmation counts differ.")

    gesture = read_json(ROOT / "evidence" / "gesture_summary.json")
    limits = (
        gesture["certified_by_fast_bound_or_solver"],
        gesture["upper_bound_on_robust_correct"],
        gesture["count_classifier_robust_correct"],
        gesture["development_clips"],
    )
    if limits != (15, 134, 156, 230):
        raise ValueError("The recorded DVS Gesture counts differ.")
    print(f"Verified {files_checked} files, the confirmation source, and the recorded results.")


if __name__ == "__main__":
    main()
