"""Byte-verified, presentation-only access to grouped demo resources."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE_INDEX_SHA256 = '6325065064e7cbc3c1d94d213404fc3da34a82377d272dae9fc734e8062c332d'
CORE_SOURCE_SHA256 = '1751d2bebfd6211bc8dceecf0222fb5cdead4a2db921e4335cf2b2e3135054f1'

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

def verify_core():
    """Check the directly imported original demo core without extracting files."""
    folder = ROOT / "core"
    content = (folder / "source.json").read_bytes()
    if sha256(content).hexdigest() != CORE_SOURCE_SHA256:
        raise ValueError("Thông tin source demo gốc không khớp")
    source = json.loads(content)
    for entry in source["files"]:
        path = folder / entry["path"]
        if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Source demo gốc bị thay đổi: " + entry["path"])
    return source
