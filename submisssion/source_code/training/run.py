"""Portable file/CLI adapter to the original published-configuration worker.

check/list/plan do not train. prepare downloads one explicitly selected public
input. run is the only action that launches fits; it never edits results/ours.
"""
import argparse
import copy
from hashlib import md5, sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "training/engine"
CONFIGS = ROOT / "configs"
RUNTIME = ROOT / ".runtime"
UPSTREAM_ARCHIVE = ROOT / "training/vendor/tabular-benchmark.zip"
UPSTREAM_ARCHIVE_SHA256 = "0b1c2688514fd9113de53fa3d5fc6a1782f5b9e1d64b9e72ce0d6f8336c808f0"


def read(path):
    return json.loads(Path(path).read_bytes())


def configure_paths():
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(SOURCE / p) for p in ("src", "notebooks/tabular", "tools/benchmarks", "scripts")]


def ensure_upstream(baseline):
    """Materialize the supplied author source; never download or overwrite edits."""
    if sha256(UPSTREAM_ARCHIVE.read_bytes()).hexdigest() != UPSTREAM_ARCHIVE_SHA256:
        raise ValueError("Bundled author archive changed")
    expected = baseline["sha256_lf"]
    with zipfile.ZipFile(UPSTREAM_ARCHIVE) as archive:
        entries = archive.infolist()
        if len(entries) != len(expected) or {entry.filename for entry in entries} != set(expected):
            raise ValueError("Unexpected author archive members")
        if sum(entry.file_size for entry in entries) > 4 * 1024**2:
            raise ValueError("Author archive exceeds its source-size limit")
        verified = []
        for entry in entries:
            path = (SOURCE / "upstream" / entry.filename).resolve()
            try:
                path.relative_to((SOURCE / "upstream").resolve())
            except ValueError:
                raise ValueError("Invalid author archive path") from None
            if entry.is_dir() or stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFREG:
                raise ValueError("Only regular source files are permitted")
            content = archive.read(entry)
            if sha256(content.replace(b"\r\n", b"\n")).hexdigest() != expected[entry.filename]:
                raise ValueError("Author source checksum differs: " + entry.filename)
            if path.exists() and sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected[entry.filename]:
                raise ValueError("Preserve modified extracted source: " + entry.filename)
            verified.append((path, content))
        for path, content in verified:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(content)


def verify_sources():
    pins = read(SOURCE / "docs/FROZEN_SOURCES.json")
    for name, expected in pins["files"].items():
        if sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen training source changed: " + name)
    baseline = read(SOURCE / "docs/UPSTREAM_BASELINE.json")
    ensure_upstream(baseline)
    for name, expected in baseline["sha256_lf"].items():
        if sha256((SOURCE / "upstream" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError("Original author source changed: " + name)
    return {"frozen_training_files": len(pins["files"]), "author_files": len(baseline["sha256_lf"])}


def conditions():
    return read(CONFIGS / "published_conditions.json")


def jobs_for_cell(cell):
    configure_paths()
    from demo_pilot_identity import scientific_key

    cfg = cell["configuration"]
    seeds = cell["required_seeds"]
    keys = [scientific_key(cell["task"], cell["model"], seed, cfg) for seed in seeds]
    # The stored export sorts identities lexically, not by seed index.
    if len(keys) != len(set(keys)) or set(keys) != set(cell["scientific_keys"]):
        raise ValueError("Saved scientific identity differs: " + cell["cell_id"])
    device = cfg.get("model__device", "cpu") if cfg["model_type"] == "skorch" else "cpu"
    return [dict(key=key, task=cell["task"], model=cell["model"], seed=seed,
                 required_seeds=seeds, configuration=copy.deepcopy(cfg),
                 recipe={k: v for k, v in cfg.items() if k.startswith("transform__")},
                 device=device, group=cell["mechanism"], timeout_seconds=1800,
                 published_provenance=dict(source_record=cell["source_record"],
                                           source="configs/published_conditions.json",
                                           no_default_config_merged=True))
            for seed, key in zip(seeds, keys)]


def runtime_path(value):
    path = Path(value).resolve()
    if RUNTIME.resolve() not in path.parents:
        raise ValueError("New plans/output must be inside source_code/.runtime/")
    return path


def save_new(path, value):
    path = runtime_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    return path


def prepare_input(task):
    """Original public transport/checks; no split, preprocessing, sampling or fit."""
    verify_sources()
    configure_paths()
    import openml

    meta = read(CONFIGS / "training_inputs.json")["tasks"][str(task)]
    cache = RUNTIME / "input-cache"
    cache.mkdir(parents=True, exist_ok=True)
    openml.config.set_cache_directory(str(cache))
    dataset = openml.datasets.get_dataset(meta["dataset_id"], download_data=False, download_qualities=False)
    actual = (int(dataset.dataset_id), int(dataset.version), dataset.md5_checksum,
              dataset.default_target_attribute)
    expected = (meta["dataset_id"], meta["version"], meta["md5"], meta["default_target_attribute"])
    if actual != expected:
        raise ValueError("Public dataset version/checksum/target changed")
    # Keep the exact original range/checksum transport. No Kaggle credential API is called.
    spec = importlib.util.spec_from_file_location("download_transport_base", SOURCE / "scripts/download_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from public_arff_transport import download_arff

    raw = cache / "org/openml/www/datasets" / str(meta["dataset_id"]) / "dataset.arff"
    download_arff(dataset.url, raw, meta["md5"])
    if md5(raw.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != meta["md5"]:
        raise ValueError("Public input checksum differs")
    return cache, dataset, meta


def worker_environment(work, cache):
    return dict(os.environ, TABULAR_PILOT_ROOT=str(SOURCE), TABULAR_PILOT_WORK=str(work),
                TABULAR_PILOT_CACHE=str(cache), TABULAR_PILOT_INPUTS=str(CONFIGS / "training_inputs.json"),
                WANDB_MODE="disabled", WANDB_ERROR_REPORTING="false", MPLBACKEND="Agg",
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def bounded_process(command, work, env, timeout=1800):
    """Original per-fit ceiling; leave all artifacts, terminate only own children."""
    process = subprocess.Popen(command, cwd=str(work), env=env)
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        import psutil

        try:
            descendants = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            descendants = []
        for child in reversed(descendants):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        process.wait()
        raise RuntimeError("Original 1800s ceiling reached; partial output retained")
    if code:
        raise RuntimeError("Original worker failed; logs/output retained; no automatic retry")


def run_plan(plan_path, output):
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("Use the supplied Python 3.8 training environment")
    verify_sources()
    plan = read(plan_path)
    if plan["fit_timeout_seconds"] != 1800 or not plan["jobs"]:
        raise ValueError("Invalid original-worker plan")
    saved = {j["key"]: j for c in conditions() for j in jobs_for_cell(c)}
    for job in plan["jobs"]:
        if job != saved[job["key"]]:
            raise ValueError("Plan differs from its saved published configuration")
    caches = [prepare_input(task)[0] for task in sorted({j["task"] for j in plan["jobs"]})]
    work = runtime_path(output)
    work.mkdir(parents=True, exist_ok=False)
    save_new(work / "plan.json", plan)
    shutil.copyfile(SOURCE / "tools/benchmarks/demo_pilot_worker.py", work / "repeat_seed_adapter.py")
    env = worker_environment(work, caches[0])
    for index, job in enumerate(plan["jobs"]):
        bounded_process([sys.executable, "-B", str(SOURCE / "tools/benchmarks/published_pilot_worker.py"),
                         str(work / "plan.json"), str(index)], work, env)
        record = read(work / "runs" / job["key"] / "demo-result.json")
        if record["result"]["state"] != "completed" or record["result"]["config"] != job["configuration"]:
            raise RuntimeError("Incomplete/changed fit; no result substituted")
    print(json.dumps({"output": str(work), "fits": len(plan["jobs"]), "saved_results_unchanged": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="Verify packaged source/configs; no download or fit")
    listing = commands.add_parser("list", help="List saved condition cells; no fit")
    for command in [listing, commands.add_parser("plan", help="Write one exact condition plan; no fit")]:
        command.add_argument("--task")
        command.add_argument("--model", choices=("rf", "gbt", "resnet", "ft_transformer"))
        command.add_argument("--mechanism", choices=("noise_features", "rotation", "target_smoothing", "feature_removal"))
        command.add_argument("--cell", help="Full cell id or unambiguous prefix")
    commands.choices["plan"].add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Download one pinned public input; no fit")
    prepare.add_argument("--task", required=True)
    run = commands.add_parser("run", help="Explicit original-model training, isolated output")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "check":
        proof = verify_sources()
        rows = conditions()
        for row in rows:
            jobs_for_cell(row)
        print(json.dumps(dict(proof, condition_cells=len(rows), new_training_fits=0)))
    elif args.action == "prepare":
        cache, _, _ = prepare_input(args.task)
        print(json.dumps({"verified_public_cache": str(cache), "training_started": False}))
    elif args.action in {"list", "plan"}:
        selected = [c for c in conditions()
                    if all(getattr(args, key) is None or str(c[key]) == getattr(args, key)
                           for key in ["task", "model", "mechanism"])
                    and (args.cell is None or c["cell_id"].startswith(args.cell))]
        if args.action == "list":
            for row in selected:
                print(json.dumps({k: row[k] for k in ["cell_id", "task", "model", "mechanism", "condition", "required_seeds"]}))
        else:
            if len(selected) != 1:
                parser.error("Select exactly one saved cell with --cell (use list first)")
            plan = {"fit_timeout_seconds": 1800, "jobs": jobs_for_cell(selected[0])}
            save_new(args.output, plan)
            print(json.dumps({"plan": str(args.output), "fits": len(plan["jobs"]), "training_started": False}))
    else:
        run_plan(args.plan, args.output)


if __name__ == "__main__":
    main()
