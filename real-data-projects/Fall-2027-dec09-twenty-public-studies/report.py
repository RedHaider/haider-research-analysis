"""Verify experiment outputs, render reports and register single-project completions."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
studies = json.loads((ROOT / "studies.json").read_text(encoding="utf-8-sig"))
summary = [
    "# Public-data companion studies",
    "",
    "Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.",
    "",
    "| Professor | Study | Metric | Baseline | Neural model |",
    "|---|---|---|---:|---:|",
]
completed = []
for study in studies:
    key = study["id"]
    folder = ROOT / key
    path = folder / "metrics.json"
    if not path.is_file():
        continue
    result = json.loads(path.read_text(encoding="utf8"))
    a, b = result["baseline"], result["deep"]
    data = result["dataset"]
    assert result["study"]["id"] == key and b["parameters"] >= 100000
    assert data["missing_after_imputation"] == 0
    for arm in (a, b):
        for value in arm["test"].values():
            if isinstance(value, (int, float)):
                assert math.isfinite(value)
        cm = arm["test"].get("confusion")
        if cm:
            assert sum(map(sum, cm)) == data["partitions"]["test"]["rows"]
    primary = "rmse" if study["dataset"] in ("pixel", "energy", "housing", "ecg_hr") else "f1"
    report = [
        f'# {study["title"]}',
        "",
        f'{study["name"]} · {key}',
        "",
        "## Research connection",
        "",
        study["scope"],
        "",
        f'Selected reference — [{study["selected"][0]}]({study["selected"][1]})',
        "",
        "Other papers listed in the tracker",
        "",
    ]
    report.extend(
        f"- [{title}]({url})"
        for title, url in study["references"]
        if [title, url] != study["selected"]
    )
    report.extend(
        [
            "",
            "## Dataset and split",
            "",
            f"[Public data source]({data['source']})",
            "",
            f"{data['rows']:,} examples and {data['features']:,} model inputs. The experiment contained {data['missing_cells_before_imputation']:,} missing values before training-set mean imputation and {data['missing_after_imputation']:,} afterward.",
            "",
            "| Partition | Rows | Negative / positive |",
            "|---|---:|---|",
        ]
    )
    for part, v in data["partitions"].items():
        counts = v["class_counts"]
        counts = (
            " / ".join(map(str, counts)) if counts is not None else "Continuous target"
        )
        report.append(f"| {part} | {v['rows']} | {counts} |")
    report.extend(
        [
            "",
            "## Evaluation",
            "",
            "The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.",
            "",
            "| Metric | Baseline | Neural model | Relative change |",
            "|---|---:|---:|---:|",
        ]
    )
    for field, delta in result["test_delta"].items():
        pct = delta["relative_pct"]
        pct = f"{pct:+.2f}%" if pct is not None else "Undefined"
        report.append(
            f"| {field} | {a['test'][field]:.5g} | {b['test'][field]:.5g} | {pct} |"
        )
    for k in (
        "parameters",
        "training_seconds",
        "cpu_seconds",
        "batch_inference_seconds",
        "post_fit_rss_mib",
        "process_peak_mib",
    ):
        report.append(f"| {k} | {a[k]:.5g} | {b[k]:.5g} | |")
    if "confusion" in a["test"]:
        am, bm = a["test"]["confusion"], b["test"]["confusion"]
        report.extend(
            [
                "",
                f"Confusion matrices are ordered as TN/FP, FN/TP. They change from {am} to {bm}. The neural model changes false positives by {bm[0][1]-am[0][1]:+d} and false negatives by {bm[1][0]-am[1][0]:+d}.",
                f"Validation-selected thresholds are {a['threshold']:.3f} and {b['threshold']:.3f}.",
            ]
        )
    report.extend(
        [
            "",
            f"Train, validation and test {primary.upper()} for the baseline are {a['train'][primary]:.3f}, {a['validation'][primary]:.3f} and {a['test'][primary]:.3f}. The corresponding neural scores are {b['train'][primary]:.3f}, {b['validation'][primary]:.3f} and {b['test'][primary]:.3f}. Train-to-test deterioration may reflect overfitting, cohort shift, or both.",
            "",
            "This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.",
            "",
            "## Reproduce",
            "",
            f"`python train.py {key}` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.",
            "",
            "Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.",
        ]
    )
    if study["dataset"] in ("ecg", "ecg_hr"):
        report.extend(["", "ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation."])
    tree_path = folder / "tree-baseline.json"
    if tree_path.is_file():
        tree = json.loads(tree_path.read_text(encoding="utf8"))
        report.extend(["", "## Additional comparator", "", "Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).", "", f"Held-out {primary.upper()} was {tree['test'][primary]:.4f} for the tree and {b['test'][primary]:.4f} for the neural model."])
    (folder / "README.md").write_text("\n".join(report) + "\n", encoding="utf8")
    summary.append(
        f"| {study['name']} | [{study['title']}]({key}/README.md) | {primary.upper()} | {a['test'][primary]:.3f} | {b['test'][primary]:.3f} |"
    )
    completed.append((study, path))
if len(completed) != len(studies):
    missing = {s["id"] for s in studies} - {s["id"] for s, _ in completed}
    raise SystemExit("Incomplete runs: " + ", ".join(sorted(missing)))
(ROOT / "README.md").write_text("\n".join(summary) + "\n", encoding="utf8")
print(
    f"Verified {len(completed)} studies, and metric files."
)
