"""Explicit, source-budget estimates. Never equate a representative grid to paper."""

import json

from demo import evidence as E

TARGET_PATH = E.DATA / "progress_targets.json"
CASE_COLUMN = "Đã chạy đủ trường hợp (%)"
BUDGET_COLUMN = "So với ngân sách tìm tham số (%)"
MECHANISMS = {
    "Figure 2": "target_smoothing",
    "Figure 3": "feature_removal",
    "Figure 4a": "feature_removal",
    "Figure 4b": "noise_features",
    "Figure 5": "rotation",
}


def estimate(
    numerator, denominator, basis, missing="Chưa replay đầy đủ protocol/HPO gốc"
):
    if denominator <= 0 or numerator < 0 or numerator > denominator:
        raise ValueError("Tử số/mẫu số ước lượng không hợp lệ")
    return {
        "percent": 100 * numerator / denominator,
        "numerator": numerator,
        "denominator": denominator,
        "basis": basis,
        "missing": missing,
    }


def case_coverage(numerator, denominator, basis, *, lower_bound=False):
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise ValueError("Độ phủ trường hợp không hợp lệ")
    return {
        "case_percent": 100 * numerator / denominator,
        "case_numerator": numerator,
        "case_denominator": denominator,
        "case_basis": basis,
        "case_lower_bound": lower_bound,
    }


def progress_fields(item, *, training=True):
    return {
        CASE_COLUMN: item["case_percent"] if training else None,
        BUDGET_COLUMN: item["percent"] if training else None,
        "Cơ sở trường hợp": item["case_basis"],
        "Mức tối thiểu": item["case_lower_bound"],
        "Trường hợp được tính": item["case_numerator"],
        "Trường hợp tham chiếu": item["case_denominator"],
        "Cơ sở ước lượng": item["basis"],
        "Cấu hình được tính": item["numerator"],
        "Ngân sách tham chiếu": item["denominator"],
    }


def benchmark_cases(pairs, coverage):
    balanced = E.csv("reproduce/results/balanced_scores.csv")
    other_neural = 0
    for _, panel in balanced.groupby(["data_kind", "task_type"]):
        model_count = len(set(panel.model) & {"MLP", "Resnet", "FT Transformer"})
        other_neural += int(panel.datasets.iloc[0]) * model_count
    # Disjoint model families prevent double counting. Defaults have exactly one
    # configuration per dataset/model. Other models get credit only on the saved
    # balanced cohorts; HPO totals do not prove every dataset/model was covered.
    defaults = int(
        coverage.loc[
            ["default_numeric_trees", "default_categorical_trees", "saint"], "complete"
        ].sum()
    )
    hgbt = (
        int(coverage.loc["hgbt", "reference"] // 400)
        if coverage.loc["hgbt", "complete"] == coverage.loc["hgbt", "reference"]
        else 0
    )
    return case_coverage(
        defaults + hgbt + other_neural,
        pairs,
        f"Ít nhất {defaults} cặp default cây/SAINT + {hgbt} cặp HGBT + {other_neural} cặp MLP/ResNet/FT trong cohort cân bằng, trên {pairs} cặp gốc. Các nhóm model tách biệt; chưa suy ra cặp còn lại từ tổng cấu hình HPO.",
        lower_bound=True,
    )


def benchmark_breakdown():
    """Figure1 subrows retain paper denominators; catalog completion stays explicit."""
    coverage = E.csv("reproduce/results/coverage.csv").set_index("key")
    source = E.csv("figures/figure_01.csv")
    balanced = E.csv("reproduce/results/balanced_scores.csv")
    rows = []
    for key, label, kind, models, default_key in [
        (
            "numeric_hpo",
            "Numeric · Tree-based RF/GBT/XGB",
            "numeric",
            {"RandomForest", "GradientBoostingTree", "XGBoost"},
            "default_numeric_trees",
        ),
        (
            "numeric_neural_hpo",
            "Numeric · DNN",
            "numeric",
            {"MLP", "Resnet", "FT Transformer", "SAINT"},
            None,
        ),
        (
            "categorical_hpo",
            "Categorical · Tree-based RF/GBT/XGB",
            "categorical",
            {"RandomForest", "GradientBoostingTree", "XGBoost"},
            "default_categorical_trees",
        ),
        (
            "hgbt",
            "Categorical · Tree-based HGBT",
            "categorical",
            {"HistGradientBoostingTree"},
            None,
        ),
        (
            "categorical_neural_hpo",
            "Categorical · DNN",
            "categorical",
            {"MLP", "Resnet", "FT Transformer", "SAINT"},
            None,
        ),
    ]:
        prefix = "numerical" if kind == "numeric" else kind
        original = source.loc[source.panel.str.startswith(prefix)]
        pairs = sum(
            int(panel.datasets.iloc[0]) * len(set(panel.model_name) & models)
            for _, panel in original.groupby("panel")
        )
        complete = int(coverage.loc[key, "complete"])
        catalog = int(coverage.loc[key, "reference"])
        catalog_percent = 100 * complete / catalog
        if default_key:
            cases = int(coverage.loc[default_key, "complete"])
            case_basis = f"{cases}/{pairs} cặp dataset-model có default đủ seed; một cặp chỉ tính một lần, không yêu cầu đủ 400 cấu hình."
        elif key == "hgbt":
            # At most400 unique nondefault configurations per pair. The count
            # therefore proves at least ceil(complete/400) covered pairs.
            cases = (complete + 399) // 400
            case_basis = f"{cases}/{pairs} cặp HGBT có output đủ seed, suy ra từ {complete:,} cấu hình (tối đa 400/cặp)."
        else:
            cases = 0
            for _, panel in balanced.loc[balanced.data_kind.eq(kind)].groupby(
                "task_type"
            ):
                cases += int(panel.datasets.iloc[0]) * len(set(panel.model) & models)
            case_basis = f"Ít nhất {cases}/{pairs} cặp DNN có cấu hình đủ seed trong cohort đối chứng đã xác minh. Tổng số cấu hình không chứng minh mọi cặp ngoài cohort đã có output."
        item = estimate(
            complete,
            pairs * 400,
            f"{complete:,}/{pairs * 400:,} = {pairs} cặp model-dataset của Figure1 × 400 cấu hình. Catalog tự chạy: {complete:,}/{catalog:,} ({catalog_percent:.2f}%). Hai mẫu số khác nhau được giữ riêng.",
            "Chưa xác nhận tương đương dữ liệu/split lịch sử và toàn bộ quy trình HPO; các hàng con dùng lại training của Figure1, không cộng lần hai.",
        )
        item.update(case_coverage(cases, pairs, case_basis, lower_bound=cases < pairs))
        rows.append(
            dict(
                key=key,
                label=label,
                estimate=item,
                paper_scope=f"Figure1: {pairs} cặp dataset-model × 400 cấu hình ngoài default = {pairs * 400:,}; nhóm {', '.join(sorted(models))}.",
                completed=f"Catalog: {complete:,}/{catalog:,} ({catalog_percent:.2f}%) · đủ seed",
            )
        )
    return rows


def large_cases(coverage):
    # The published 50K cohorts are smaller than all Figure1 datasets. Compare
    # actual published dataset/model pairs, not the entire local 57-setting queue.
    frames = [E.csv(f"figures/figure_{number}.csv.gz") for number in [16, 17]]
    from pandas import concat

    source = concat(frames, ignore_index=True)
    targets = set(
        source[["panel", "data__keyword", "model_name"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    catalog = E.csv("evidence/appendix_datasets.csv")
    suites = {
        "numerical_classif_large": 337,
        "numerical_regression_large": 336,
        "categorical_classif_large": 334,
        "categorical_regression_large": 335,
    }
    defaults = {
        "RandomForest",
        "GradientBoostingTree",
        "XGBoost",
        "MLP",
        "Resnet",
        "FT Transformer",
        "SAINT",
    }
    possible = set()
    for panel, dataset, model in targets:
        names = set(catalog.loc[catalog.suite.eq(suites[panel]), "repository_name"])
        if dataset in names and model in defaults:
            possible.add((panel, dataset, model))
    missing_defaults = int(
        coverage.loc["50k", "reference"] - coverage.loc["50k", "complete"]
    )
    complete = max(0, len(possible) - missing_defaults)
    return case_coverage(
        complete,
        len(targets),
        f"Ít nhất {complete}/{len(targets)} cặp dataset-model của CSV Figure16–17: {len(possible)} cặp nằm trong grid default 50K, trừ bảo thủ cả {missing_defaults} cặp default chưa đủ seed. Không cộng HGBT/nhóm khác khi bundle thiếu ánh xạ. Đây là độ phủ fit 50K; chưa xác nhận so cặp 10K/50K hoặc vẽ lại phân tích gốc.",
        lower_bound=True,
    )


def all_estimates():
    targets = json.loads(TARGET_PATH.read_bytes())["targets"]
    own = E.cells()
    results = {}
    for figure, target in targets.items():
        rows = own.loc[own.mechanism.eq(MECHANISMS[figure]) & own.full_repeats]
        # Only verified original-cohort/model/condition intersections get credit.
        conditions = {tuple(condition) for condition in target["conditions"]}
        matched = rows.loc[
            rows.dataset.isin(target["datasets"])
            & rows.model.map(E.NAMES).isin(target["models"])
            & rows.parsed.map(lambda value: tuple(value) in conditions)
        ]
        matched = matched.assign(
            condition_key=matched.parsed.map(tuple)
        ).drop_duplicates(["dataset", "model", "condition_key"])
        cases = len(target["datasets"]) * len(target["models"]) * len(conditions)
        denominator = cases * target["hpo_rank"]
        results[figure] = estimate(
            len(matched),
            denominator,
            f"{len(matched):,} cấu hình đủ seed / ({len(target['datasets'])} dataset × {len(target['models'])} model × {len(conditions)} điều kiện × ngân sách {target['hpo_rank']})",
        )
        results[figure].update(
            case_coverage(
                len(matched),
                cases,
                f"{len(matched)}/{cases} trường hợp dataset × model × điều kiện nguồn, có ít nhất một cấu hình đủ original seeds; không yêu cầu tìm lại HPO.",
            )
        )
    coverage = E.csv("reproduce/results/coverage.csv").set_index("key")
    main = E.csv("figures/figure_01.csv")
    pairs = sum(
        int(group.datasets.iloc[0]) * group.model_name.nunique()
        for _, group in main.groupby("panel")
    )
    denominator = pairs * 400
    numerator = int(
        coverage.loc[
            [
                "numeric_hpo",
                "numeric_neural_hpo",
                "categorical_hpo",
                "hgbt",
                "categorical_neural_hpo",
            ],
            "complete",
        ].sum()
    )
    benchmark = estimate(
        numerator,
        denominator,
        f"{numerator:,} cấu hình đủ seed / ({pairs} cặp dataset-model gốc × 400); gồm 59 setting Figure 1, không rút xuống 57",
        "Ước lượng khối lượng; chưa chứng minh khớp chuỗi sampler và mọi dataset lịch sử",
    )
    benchmark.update(benchmark_cases(pairs, coverage))
    for figure in ["Figure 1", "Figure 6–7", "Figure 12–15"]:
        results[figure] = dict(benchmark)
        if figure != "Figure 1":
            results[figure]["basis"] += (
                "; dùng lại ngân sách training Figure 1, không đếm là thực nghiệm mới"
            )
            results[figure]["missing"] += (
                "; biểu đồ tự chạy đúng phép tổng hợp còn thiếu"
            )
            results[figure]["case_basis"] += (
                " Dùng lại độ phủ training benchmark; chưa chứng minh đã hoàn thành phép tổng hợp riêng của Figure này."
            )
    large = int(
        json.loads((E.ROOT / "reproduce/results/run_status.json").read_bytes())[
            "large_cap_hpo_groups"
        ]
    )
    results["Figure 8–11, 16–17"] = estimate(
        large,
        denominator,
        f"{large:,} nhóm HPO 50K đủ repeats trong snapshot / {denominator:,} ngân sách cấu hình tham chiếu như Figure 1; không cộng default",
        "Ước lượng từ tổng nhóm đã audit; bundle chưa đủ chi tiết để khẳng định khớp từng cohort và paired analysis gốc",
    )
    results["Figure 8–11, 16–17"].update(large_cases(coverage))
    mechanisms = [results[key] for key in MECHANISMS]
    results["Figure 18, 20–24"] = estimate(
        sum(item["numerator"] for item in mechanisms),
        sum(item["denominator"] for item in mechanisms),
        "Tổng cấu hình / ngân sách của Figure 2, 3, 4a, 4b, 5; chỉ là phân rã theo dataset, không cộng lần hai",
    )
    results["Figure 18, 20–24"].update(
        case_coverage(
            sum(item["case_numerator"] for item in mechanisms),
            sum(item["case_denominator"] for item in mechanisms),
            "Độ phủ các trường hợp nguồn của Figure2,3,4a,4b,5; tái sử dụng fit, không đếm như training mới. Chưa đồng nghĩa hoàn tất mọi phân tích theo dataset.",
        )
    )
    for figure in [
        "Figure 19",
        "Figure 25–32",
        "Figure 33–34",
        "Figure 35–38",
        "Figure 39–40",
    ]:
        results[figure] = estimate(
            0,
            1,
            "Chưa có output tự train đúng nhánh được xác minh trong snapshot; demo minh họa và CSV tác giả không tính",
            "Cần thực nghiệm tự train đúng phạm vi này",
        )
        results[figure].update(
            {
                "case_percent": 0.0,
                "case_numerator": 0,
                "case_denominator": None,
                "case_basis": "Chưa có trường hợp tự train đúng nhánh được kiểm chứng; CSV tác giả và demo nhỏ không được cộng.",
                "case_lower_bound": False,
            }
        )
    results["A.1–A.3"] = estimate(
        0,
        1,
        "Mục tài liệu, không cộng vào tỷ lệ tự train; danh mục và HPO được báo riêng",
        "Đối chiếu tài liệu đã có; không phải training",
    )
    results["A.4"] = estimate(
        0,
        1,
        "Hồi quy từ CSV tác giả được báo ở phần phân tích, không tính là tự train",
        "Đã phân tích 4/4 hồi quy và đối chiếu R; không tự train benchmark",
    )
    results["A.5–A.10"] = estimate(
        0,
        1,
        "Training bổ sung chưa có bằng chứng đầy đủ; phân tích CSV và tài liệu được ghi riêng",
        "Xem từng Figure; không gộp thành % full paper",
    )
    for key in ["A.1–A.3", "A.4", "A.5–A.10"]:
        results[key].update(
            {
                "case_percent": None,
                "case_numerator": None,
                "case_denominator": None,
                "case_basis": "Mục tài liệu/phân tích; xem trạng thái công việc, không quy thành trường hợp training.",
                "case_lower_bound": False,
            }
        )
    return results


def figure_estimate(number, values=None):
    values = all_estimates() if values is None else values
    if number == 4:
        a, b = values["Figure 4a"], values["Figure 4b"]
        result = estimate(
            a["numerator"] + b["numerator"],
            a["denominator"] + b["denominator"],
            "Hai nhánh 4a/4b theo tổng ngân sách cấu hình",
        )
        result.update(
            case_coverage(
                a["case_numerator"] + b["case_numerator"],
                a["case_denominator"] + b["case_denominator"],
                "Tổng trường hợp hai nhánh 4a và 4b, chỉ đếm mỗi trường hợp một lần trong nhánh.",
            )
        )
        return result
    for key, numbers in [
        ("Figure 1", [1]),
        ("Figure 2", [2, 18]),
        ("Figure 3", [3, 20]),
        ("Figure 4a", [22]),
        ("Figure 4b", [21]),
        ("Figure 5", [5, 23, 24]),
        ("Figure 6–7", [6, 7]),
        ("Figure 8–11, 16–17", [8, 9, 10, 11, 16, 17]),
        ("Figure 12–15", [12, 13, 14, 15]),
        ("Figure 19", [19]),
        ("Figure 25–32", list(range(25, 33))),
        ("Figure 33–34", [33, 34]),
        ("Figure 35–38", list(range(35, 39))),
        ("Figure 39–40", [39, 40]),
    ]:
        if number in numbers:
            return values[key]
    raise ValueError("Không có Figure trong paper")
