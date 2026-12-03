"""Run the saved numeric HPO protocol with the original model worker.

The sampler, auto repeats, split, transforms and training use pipeline/ and workers/.
Only 'run' starts training. Categorical/SAINT/50K workers are retained in workers/.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import mechanisms as package


def prepare(task):
    import numpy as np

    _, dataset, meta = package.prepare_input(task)
    if meta["categorical"]:
        raise ValueError("Numeric V2 cache only; use archived direct-author extension worker for mixed data")
    x, y, categories, names = dataset.get_data(dataset_format="array", target=dataset.default_target_attribute)
    if (categories is not None and any(categories)) or x.dtype != np.float32:
        raise ValueError("Input no longer matches the original numeric cache boundary")
    if meta["regression"]:
        if y.dtype != np.float64:
            raise ValueError("Preserve original float64 regression target")
    else:
        y = y.astype(np.int64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite public input; do not silently filter rows")
    folder = package.RUNTIME / "numeric-inputs/tasks" / str(task)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = folder / "dataset.npz"
    if arrays.exists():
        with np.load(arrays, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["x"], x)
            np.testing.assert_array_equal(old["y"], y)
    else:
        np.savez_compressed(arrays, x=x, y=y)
    metadata = dict(id=str(task), name=meta["name"], task="regression" if meta["regression"] else "classification",
                    suite_id=meta["suite"], rows=len(x), features=x.shape[1], feature_names=list(names),
                    openml_dataset_id=meta["dataset_id"], dataset_version=meta["version"],
                    execution_track="author-adapter-v2", numeric_only=True, public_only=True,
                    sha256=sha256(arrays.read_bytes()).hexdigest(), x_dtype=str(x.dtype), y_dtype=str(y.dtype))
    manifest = folder / "manifest.json"
    if manifest.exists():
        if package.read(manifest) != metadata:
            raise ValueError("Preserve different existing cache metadata")
    else:
        package.save_new(manifest, metadata)
    print(json.dumps({"input": str(folder), "training_started": False}))


def plan(task, model, candidate, output):
    package.verify_sources()
    package.configure_paths()
    from workers.numeric import Adapter, validate_request
    from pipeline.search import configuration

    cache = package.RUNTIME / "numeric-inputs"
    adapter = Adapter(cache)
    _, _, meta = adapter.load(str(task))
    # Execute the original n_iter=auto branch, never the old fixed-SEEDS planner.
    seeds = adapter.author_seeds(str(task), model=model, index=candidate)["seed_indices"]
    cfg = configuration(model, meta["task"] == "regression", candidate)
    manifest = cache / "tasks" / str(task) / "manifest.json"
    requests = []
    for seed in seeds:
        request = dict(execution_track="author-adapter-v2", dataset=str(task), models=[model],
                       case="baseline", seed=seed, epochs=300, train_limit=10000, holdout_limit=50000,
                       device="cuda" if model in ("mlp", "resnet", "ft_transformer") else "cpu",
                       timeout_seconds=1800, noise_multiplier=2, benchmark_config_index=candidate,
                       benchmark_config=cfg, required_seed_indices=seeds,
                       input_manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
        validate_request(request)
        requests.append(request)
    package.save_new(output, {"requests": requests})
    print(json.dumps({"plan": str(output), "fits": len(requests), "training_started": False}))


def execute(plan_path, output):
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("Use the supplied Python 3.8 training environment")
    package.verify_sources()
    package.configure_paths()
    from workers.numeric import validate_request

    work = package.runtime_path(output)
    work.mkdir(parents=True, exist_ok=False)
    plan_data = package.read(plan_path)
    for index, request in enumerate(plan_data["requests"]):
        validate_request(request)
        request_file = package.save_new(work / ("request-%03d.json" % index), request)
        package.bounded_process([sys.executable, "-B", str(package.SOURCE / "workers/numeric.py"),
                                 "--request", str(request_file), "--cache-root", str(package.RUNTIME / "numeric-inputs"),
                                 "--output-root", str(work / "runs")], work,
                                package.worker_environment(work, package.RUNTIME / "input-cache"))
        identifier = sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
        folder = work / "runs" / identifier
        result_file = folder / ("result.json" if (folder / "result.json").exists() else "status.json")
        if package.read(result_file)["state"] != "completed":
            raise RuntimeError("Original V2 fit did not complete; keep output and do not substitute a score")
    print(json.dumps({"output": str(work), "saved_results_unchanged": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    prepare_parser = subs.add_parser("prepare", help="Prepare one public original-dtype input; no fit")
    prepare_parser.add_argument("--task", required=True)
    plan_parser = subs.add_parser("plan", help="Freeze one original-registry config and auto seeds; no fit")
    plan_parser.add_argument("--task", required=True)
    plan_parser.add_argument("--model", choices=("rf", "gbt", "xgb", "hgbt", "mlp", "resnet", "ft_transformer"), required=True)
    plan_parser.add_argument("--candidate", type=int, choices=range(401), required=True, metavar="0..400")
    plan_parser.add_argument("--output", type=Path, required=True)
    run_parser = subs.add_parser("run", help="Explicitly execute original V2 fits")
    run_parser.add_argument("--plan", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.task)
    elif args.action == "plan":
        plan(args.task, args.model, args.candidate, args.output)
    else:
        execute(args.plan, args.output)


if __name__ == "__main__":
    main()
