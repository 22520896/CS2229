"""Maintainer CLI: join existing audited scores and refresh only the demo CSV.

Reads the frozen25Nov group table, hash-bound incremental audits, and the28Nov
report already packaged in reproduce/. Does not contact hosts, train, or alter
historical evidence. Numeric ZIPs were audited upstream; this export verifies
their audit/summary pins, not every historical archive again.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.reproduce_analysis import summarize  # noqa: E402
from demo.evidence import source_hash  # noqa: E402

BASE = "reports/verified/user-stop-existing25-20261125"
FINAL = "reports/verified/summary-20261127-final/coverage.json"
DAWN = "reports/verified/dawn28-20261128/report-data.json"
MODEL_NAMES = {
    "rf": "RandomForest",
    "gbt": "GradientBoostingTree",
    "xgb": "XGBoost",
    "hgbt": "HistGradientBoostingTree",
    "mlp": "MLP",
    "resnet": "Resnet",
    "ft_transformer": "FT Transformer",
    "saint": "SAINT",
}
MODEL_IDS = {v: k for k, v in MODEL_NAMES.items()}
CaseKey = tuple[str, str, int, int]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare(research, candidates_path):
    research = research.resolve()
    pins: dict[str, str] = {}

    def source(path, pin=None):
        path = Path(path)
        if not path.is_absolute():
            path = research / path
        content = path.read_bytes()
        actual = sha256(content).hexdigest()
        if pin is not None and actual != pin:
            raise ValueError("Source hash mismatch: " + path.name)
        # Keep evidence provenance, without workstation-specific home prefixes.
        label = (
            path.relative_to(research).as_posix()
            if path.is_relative_to(research)
            else "external/" + path.as_posix().split("/tabular-study/")[-1]
        )
        if label in pins and pins[label] != actual:
            raise ValueError("Changed source while exporting")
        pins[label] = actual
        return json.loads(content) if path.suffix == ".json" else content

    # Preserve all old scientific sources byte-for-byte; export to a new namespace.
    old_proof = source(BASE + "/a1-R/inputs.json")
    old_csv = research / "runtime/user-stop-existing25-20261125/a1/groups.csv"
    source(old_csv, old_proof["input_csv_sha256"])
    groups = pd.read_csv(
        old_csv, dtype={"data__keyword": str}, float_precision="round_trip"
    )
    keys = {
        (r.data__keyword, MODEL_IDS[r.model_name], 10000, r.candidate)
        for r in groups.itertuples()
    }
    tasks = set(old_proof["matched_tasks"])
    metadata = {
        r.data__keyword: (r.data_kind, r.task_type) for r in groups.itertuples()
    }

    # Certify the Python reducer against the immutable old R output first.
    old_curves, old_panels = summarize(groups)
    old_pieces = []
    for panel in old_panels:
        file = f"{panel['group']}-{panel['task']}-aggregate.csv"
        path = research / BASE / "a1-R" / file
        old_audit = source(BASE + "/a1-R/audit.json")
        entry = next(r for r in old_audit["rows"] if r["aggregate_file"] == file)
        source(path, entry["aggregate_sha256"])
        old_pieces.append(
            pd.read_csv(path).assign(group=panel["group"], task=panel["task"])
        )
    expected = pd.concat(old_pieces).set_index(
        ["group", "task", "model_name", "hpo_budget"]
    )
    actual = old_curves.set_index(["group", "task", "model_name", "hpo_budget"])
    columns = ["min_test", "max_test", "mean_test"]
    difference = (
        (expected[columns] - actual.loc[expected.index, columns]).abs().max().max()
    )
    np.testing.assert_allclose(
        actual.loc[expected.index, columns], expected[columns], rtol=1e-12, atol=1e-12
    )
    print("Frozen R parity passed", float(difference), flush=True)

    audits: dict[str, str] = {}
    chain: set[str] = set()
    coverage = source(FINAL)
    path, current = FINAL, coverage
    while True:
        if path in chain:
            raise ValueError("Cyclic coverage chain")
        chain.add(path)
        if current.get("project_checkpoint") != BASE + "/results.json":
            raise ValueError("Unexpected checkpoint in coverage chain")
        for name, pin in current.get("audit_sources", {}).items():
            if audits.setdefault(name, pin) != pin:
                raise ValueError("Conflicting audit source")
        if not current.get("previous_coverage"):
            break
        path = current["previous_coverage"]
        current = source(path, current.get("previous_coverage_sha256"))

    allowed = {tuple(k) for k in coverage["benchmark_groups_new"]} - keys
    allowed = {k for k in allowed if k[0] in tasks and k[2] == 10000 and k[3] <= 400}
    observations: dict[CaseKey, dict[int, tuple[float, float, float]]] = defaultdict(
        dict
    )
    required: dict[CaseKey, list[int]] = {}
    seen_ids: set[str] = set()
    observation_sources: dict[tuple[CaseKey, int], str] = {}
    duplicate_fits: list[dict] = []
    summary_priorities: dict[str, int] = {}
    states: Counter[str] = Counter()
    summaries: dict[str, Path] = {}
    unresolved = {}

    def add_summary(path, pin):
        path = Path(path)
        if not path.is_absolute():
            path = research / path
        if pin in summaries:
            return
        value = source(path, pin)
        summaries[pin] = path
        for record in value["records"]:
            # Prefix/terminal overlap is evidence history, not a second candidate.
            identity = record["id"]
            if identity in seen_ids:
                continue
            seen_ids.add(identity)
            states[record["state"]] += 1
            if record["state"] != "completed":
                continue
            result = record["result"]
            if "request" in record:
                job = record["request"]
                assert job["execution_track"] == "author-adapter-v2"
                key = (
                    job["dataset"],
                    job["models"][0],
                    10000,
                    job["benchmark_config_index"],
                )
                (result,) = result["results"]
                seeds, seconds = job["required_seed_indices"], result["fit_seconds"]
            else:
                job = result["job"]
                index = re.search(r"-c(\d+)$", job["branch"])
                key = (
                    job["task"],
                    job["model"],
                    job["train_cap"],
                    int(index[1]) if index else 0,
                )
                seeds, seconds = job["required_seeds"], result["elapsed_seconds"]
            if key not in allowed:
                continue
            seed = job["seed"]
            assert required.setdefault(key, seeds) == seeds and seed in seeds
            metric = "r2" if metadata[key[0]][1] == "regression" else "accuracy"
            values = (
                result["metrics"]["validation"][metric],
                result["metrics"]["test"][metric],
                seconds,
            )
            assert all(map(math.isfinite, values))
            if seed in observations[key]:
                # A repeated execution must never replace a frozen observation.
                previous = observation_sources[key, seed]
                if summary_priorities[pin] < summary_priorities[previous]:
                    later = observations[key][seed]
                    observations[key][seed] = values
                    observation_sources[key, seed] = pin
                    previous, pin_for_log, earlier, later_values = (
                        pin,
                        previous,
                        values,
                        later,
                    )
                else:
                    pin_for_log, earlier, later_values = (
                        pin,
                        observations[key][seed],
                        values,
                    )
                duplicate_fits.append(
                    dict(
                        case_key=list(key),
                        seed=seed,
                        retained_summary=previous,
                        repeated_summary=pin_for_log,
                        validation_delta=later_values[0] - earlier[0],
                        test_delta=later_values[1] - earlier[1],
                    )
                )
            else:
                observations[key][seed] = values
                observation_sources[key, seed] = pin

    # Earliest certified observations remain frozen; never choose a rerun by test score.
    for priority, (name, pin) in enumerate(reversed(list(audits.items()))):
        audit = source(name, pin)
        summary_priorities.setdefault(audit["summary_sha256"], priority)
        assert audit["passed"] and audit["metric_tolerance"] == 1e-12
        assert audit.get("model_refitted", False) is False
        summary = audit.get("summary_source", audit.get("summary_evidence"))
        if summary:
            add_summary(summary, audit["summary_sha256"])
        else:
            unresolved[audit["summary_sha256"]] = name
            numeric = audit.get("numeric_evidence")
            if numeric:
                neighbor = (research / numeric).with_name("paper-extensions.json")
                if neighbor.is_file() and digest(neighbor) == audit["summary_sha256"]:
                    add_summary(neighbor, audit["summary_sha256"])

    missing = set(unresolved) - summaries.keys()
    # Fallback is a fixed list of score summaries, never credentials or arbitrary JSON.
    cache_path = ROOT / ".cache/reproduce-refresh/summary-paths.json"
    cached = list(read(cache_path).values()) if cache_path.is_file() else []
    if missing:
        for candidate in (
            cached + candidates_path.read_text(encoding="utf-8-sig").splitlines()
        ):
            path = (ROOT / candidate).resolve()
            if not path.is_file():
                continue
            pin = digest(path)
            if pin in missing:
                add_summary(path, pin)
                missing.remove(pin)
            if not missing:
                break
    if missing:
        (ROOT / ".cache/reproduce-refresh/missing-summaries.json").write_text(
            json.dumps({pin: unresolved[pin] for pin in sorted(missing)}, indent=2),
            encoding="utf-8",
        )
        raise ValueError(
            f"Missing {len(missing)} pinned score summaries; do not invent curves"
        )
    cache_path.write_text(
        json.dumps({pin: str(p) for pin, p in summaries.items()}, indent=2),
        encoding="utf-8",
    )

    extra = []
    for key in sorted(allowed):
        have = observations[key]
        if sorted(have) != required.get(key):
            raise ValueError("Missing required seed: " + str(key))
        means = [
            math.fsum(have[s][i] for s in sorted(have)) / len(have) for i in range(3)
        ]
        kind, task = metadata[key[0]]
        extra.append(
            dict(
                data__keyword=key[0],
                model_name=MODEL_NAMES[key[1]],
                candidate=key[3],
                mean_val_score=means[0],
                mean_test_score=means[1],
                mean_time=means[2],
                completed_repeats=len(have),
                hp="default" if key[3] == 0 else "random",
                data_kind=kind,
                task_type=task,
            )
        )
        keys.add(key)

    dawn = source(
        DAWN,
        read(ROOT / "reproduce/results/bundle_verification.json")[
            "source_report_sha256"
        ],
    )
    assert dawn["passed"] and dawn["model_refits_during_analysis"] == 0
    native_audit = source("reports/verified/dawn28-20261128/native-audit.json")
    assert native_audit["passed"] and native_audit["model_refits"] == 0
    for item in dawn["native_sources"]:
        source(item["summary"], item["summary_sha256"])
        source(item["plan"], item["plan_sha256"])
    native = {
        tuple(item["job"]["case_key"]): item for item in dawn["native_new_fit_metrics"]
    }
    for group in dawn["native_full_repeat_groups_added"]:
        key = tuple(group["case_key"])
        assert (
            key not in keys
            and group["required_seeds"] == [0]
            and not group["carried_successful_seeds"]
        )
        item = native[key]
        assert item["proof"]["passed"] and item["proof"]["model_refits"] == 0
        if group["engine"] == "v2":
            (result,) = item["result"]["results"]
            seconds = result["fit_seconds"]
        else:
            result = item["result"]
            seconds = result["elapsed_seconds"]
        metric = "r2" if metadata[key[0]][1] == "regression" else "accuracy"
        values = [result["metrics"][part][metric] for part in ["validation", "test"]]
        assert all(map(math.isfinite, values))
        kind, task = metadata[key[0]]
        extra.append(
            dict(
                data__keyword=key[0],
                model_name=MODEL_NAMES[key[1]],
                candidate=key[3],
                mean_val_score=values[0],
                mean_test_score=values[1],
                mean_time=seconds,
                completed_repeats=1,
                hp="random",
                data_kind=kind,
                task_type=task,
            )
        )
        keys.add(key)

    groups = pd.concat([groups, pd.DataFrame(extra)], ignore_index=True)
    # Same deterministic candidate ordering as the certified original groups CSV.
    groups["model_id"] = groups.model_name.map(MODEL_IDS)
    groups = (
        groups.sort_values(["data__keyword", "model_id", "candidate"])
        .drop(columns="model_id")
        .reset_index(drop=True)
    )
    counts: Counter[str] = Counter()
    for row in groups.itertuples():
        if row.candidate:
            label = (
                "hgbt"
                if row.model_name == "HistGradientBoostingTree"
                else row.data_kind
                + (
                    "_hpo"
                    if MODEL_IDS[row.model_name] in {"rf", "gbt", "xgb"}
                    else "_neural_hpo"
                )
            )
            counts[label] += 1
    for scope_name, count in counts.items():
        assert count == dawn["previous_HPO_coverage"][scope_name]["new_verified"], (
            scope_name,
            count,
        )
    curves, panels = summarize(groups)
    target = ROOT / "demo/data"
    curves.to_csv(target / "reproduce_curves.csv", index=False, lineterminator="\n")
    # A compact metric table allows an independent reduction without training or research checkout.
    cohort = {(p["group"], p["task"], t) for p in panels for t in p["eligible_tasks"]}
    selected = groups.loc[
        [
            (r.data_kind, r.task_type, r.data__keyword) in cohort
            for r in groups.itertuples()
        ]
    ]
    selected.to_csv(
        target / "reproduce_groups.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )
    proof = dict(
        schema=1,
        passed=True,
        snapshot="2026-11-28T02:00:00+07:00",
        reducer_sha256=source_hash(ROOT / "demo/reproduce_analysis.py"),
        source_base=BASE,
        source_final=FINAL,
        source_report=DAWN,
        source_pins=pins,
        model_fits=0,
        new_jobs=0,
        validation_only_selection=True,
        default_first=True,
        shuffles=15,
        random_stream="R MT19937 seed0",
        full_required_repeats_only=True,
        failed_or_partial_groups_not_padded=True,
        independent_old_R_parity_max_error=float(difference),
        metric_tolerance=1e-12,
        historical_numeric_zips_reaudited=False,
        original_aggregates_preserved=True,
        frozen_groups=len(groups) - len(extra),
        added_full_repeat_groups=len(extra),
        final_groups=len(groups),
        final_hpo_counts=dict(counts),
        unique_increment_summary_files=len(summaries),
        increment_attempt_states=dict(states),
        duplicate_policy="Frozen base first; earliest incremental certified successful seed retained, never best test",
        duplicate_seed_executions=duplicate_fits,
        panels=panels,
        views={
            "per_model": "Same dataset cohort; each model stops at its minimum full-repeat budget across datasets",
            "balanced": "Same cohort and exact prefix at the minimum budget across all models",
        },
        files={
            name: source_hash(target / name)
            for name in ["reproduce_curves.csv", "reproduce_groups.csv.gz"]
        },
    )
    (target / "reproduce_audit.json").write_text(
        json.dumps(proof, indent=2) + "\n", encoding="utf-8"
    )
    manifest = dict(
        hash_policy="csv/json CRLF-to-LF; other files byte-exact",
        files={
            name: source_hash(target / name)
            for name in [
                "reproduce_curves.csv",
                "reproduce_groups.csv.gz",
                "reproduce_audit.json",
            ]
        },
    )
    (target / "reproduce_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(dict(groups=len(groups), added=len(extra), panels=panels)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--summary-candidates", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.research, args.summary_candidates)
