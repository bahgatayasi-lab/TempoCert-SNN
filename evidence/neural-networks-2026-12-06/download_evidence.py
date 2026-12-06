"""Reassemble the byte-identical TempoCert journal archive, verifying every part."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPOSITORY = "bahgatayasi-lab/TempoCert-SNN"
DIRECTORY = "evidence/neural-networks-2026-12-06"
MANIFEST = HERE / "archive-manifest.json"

def source(part, ref):
    local = HERE / part
    if local.is_file():
        return local.open("rb")
    safe_ref = urllib.parse.quote(ref, safe="")
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{safe_ref}/{DIRECTORY}/{part}"
    return urllib.request.urlopen(url, timeout=120)

def download(ref, destination):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / manifest["archive"]
    if output.exists():
        with output.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise FileExistsError(f"Another file already exists at {output}. Choose --output-dir.")
        print(f"Verified {output}  SHA-256 {expected}")
        return
    full_hash = hashlib.sha256()
    length = 0
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temp:
            temp_path = Path(temp.name)
            for idx, entry in enumerate(manifest["parts"], 1):
                digest = hashlib.sha256()
                size = 0
                with source(entry["path"], ref) as reader:
                    while chunk := reader.read(1024 * 1024):
                        temp.write(chunk)
                        digest.update(chunk)
                        full_hash.update(chunk)
                        size += len(chunk)
                if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                    raise ValueError(f"Part {idx} failed its size or SHA-256 check.")
                length += size
        if length != manifest["size"] or full_hash.hexdigest() != expected:
            raise ValueError("The complete archive failed its integrity check.")
        os.replace(temp_path, output)
        print(f"Verified {output}  SHA-256 {expected}")
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="main", help="Git commit, branch or tag for any missing local parts.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Directory for the verified ZIP.")
    args = parser.parse_args()
    download(args.ref, args.output_dir)
