"""Byte-verified, presentation-only access to grouped demo resources."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE_INDEX_SHA256 = '6325065064e7cbc3c1d94d213404fc3da34a82377d272dae9fc734e8062c332d'
VENDOR_SHA256 = 'dc8ab6116a2190459a627bb3192002b80e77c2a1e9ea167f5184f9b3c31d3d59'

def resource_index():
    content = (DATA / "sources.json").read_bytes()
    if sha256(content.replace(b"\r\n", b"\n")).hexdigest() != SOURCE_INDEX_SHA256:
        raise ValueError("Danh mục nguồn dữ liệu không khớp")
    return json.loads(content)

def read_resource(name):
    index = resource_index()
    entry = index["resources"][name]
    path = DATA / entry["file"]
    container = path.read_bytes()
    normalized_container = container.replace(b"\r\n", b"\n") if path.suffix in {".csv", ".json"} else container
    if sha256(normalized_container).hexdigest() != index["files"][entry["file"]]:
        raise ValueError("Nguồn dữ liệu không khớp: " + entry["file"])
    if "member" in entry:
        with zipfile.ZipFile(BytesIO(container)) as archive:
            content = archive.read(entry["member"])
    else:
        content = container
    normalized = content.replace(b"\r\n", b"\n") if name.endswith((".csv", ".json")) else content
    if sha256(normalized).hexdigest() != entry["sha256"]:
        raise ValueError("Nguồn dữ liệu không khớp: " + name)
    return content

def json_resource(name):
    return json.loads(read_resource(name))

def csv(name):
    return pd.read_csv(BytesIO(read_resource(name)), compression="gzip" if name.endswith(".gz") else None,
                       float_precision="round_trip")

def verify_sources(names=None):
    index = resource_index()
    if names is None:
        for filename, expected in index["files"].items():
            content = (DATA / filename).read_bytes()
            normalized = content.replace(b"\r\n", b"\n") if filename.endswith((".csv", ".json")) else content
            if sha256(normalized).hexdigest() != expected:
                raise ValueError("Nguồn dữ liệu không khớp: " + filename)
        names = index["resources"]
    for name in names:
        read_resource(name)
    return json_resource("reference/input_checksums.json")

def ensure_reference():
    """Restore original demo code from the shipped archive; preserve local edits."""
    path = ROOT / "vendor/tabular_trees.zip"
    content = path.read_bytes()
    if sha256(content).hexdigest() != VENDOR_SHA256:
        raise ValueError("Source demo gốc bị thay đổi")
    cache = ROOT / ".cache/reference"
    with zipfile.ZipFile(BytesIO(content)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or sum(e.file_size for e in archive.infolist()) > 1024**2:
            raise ValueError("Source demo gốc không hợp lệ")
        source = json.loads(archive.read("upstream/source.json"))
        pins = {"upstream/" + e["path"]: e["sha256"] for e in source["files"] if e["path"] != ".gitignore"}
        if set(names) != set(pins) | {"upstream/source.json", "upstream/__init__.py"}:
            raise ValueError("Source demo gốc thiếu file")
        verified = []
        for name in names:
            target = (cache / name).resolve()
            target.relative_to(cache.resolve())
            data = archive.read(name)
            if name in pins and sha256(data).hexdigest() != pins[name]:
                raise ValueError("Source demo gốc không khớp: " + name)
            if target.exists() and target.read_bytes() != data:
                raise ValueError("Giữ nguyên source đã chỉnh sửa: " + name)
            verified.append((target, data))
        for target, data in verified:
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    output.write(data)
    sys.dont_write_bytecode = True
    if str(cache) not in sys.path:
        sys.path.insert(0, str(cache))
    return source
