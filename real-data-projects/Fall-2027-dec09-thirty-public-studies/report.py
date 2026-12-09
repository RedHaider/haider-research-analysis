"""Verify experiment outputs, render reports and register single-project completions."""

import csv
import json
import math
from pathlib import Path
from study_data import is_regression

ROOT = Path(__file__).resolve().parent
studies = json.loads((ROOT / "studies.json").read_text(encoding="utf-8-sig"))
summary = [
    "# Public-data companion studies",
    "",
    "Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.",
    "",
    "| Professor | Study | Metric | Linear baseline | Boosted trees | Neural model |",
    "|---|---|---|---:|---:|---:|",
]
protocols = {
    "news": "Remove headers, footers and quoted blocks. Normalize and deduplicate exact text across splits, fit TF-IDF on the training subset, and use the official dated test set. Topic and writing-style overlap can persist.",
    "student": "Train and validate at Gabriel Pereira. Test at Mousinho da Silveira. Drop school, intermediate grades, final grade and absences from the features. The test cohort has 46 students.",
    "bike": "Use preceding-hour weather and the next hour's known calendar. Drop pairs separated by missing hours. Use a chronological split with 24-example gaps. Counts are rentals per hour.",
    "med": "Use release train, validation and test partitions. Sample within each partition, scale pixels to [0, 1], and average RGB channels where present. This is a benchmark split without external-site validation.",
    "har": "Use official test participants and hold out five training participants for validation. Both models use the released feature vectors, rather than raw sensor histories.",
    "har_sparse": "Keep 70 positive and 350 negative training windows. Validate and test on separate participants using the release's feature vectors.",
    "gas": "Train on batches 1–6, validate on batches 7–8 and test on batches 9–10. Later batches can differ in both sensor behavior and label prevalence.",
    "ecg": "Use PTB-XL patient-disjoint folds 1–8, 9 and 10. Features are precomputed ECG measurements and labels are recorded ECG findings. Performance does not establish clinical utility.",
    "forest": "Hold out wilderness areas as whole groups. Use areas 1 and 2 for training, area 3 for validation, and area 4 for testing. Omit the area indicator from inputs.",
    "housing": "Use northern tracts for training, a middle latitude band for validation, and southern tracts for testing. Target units are $100,000.",
    "fashion": "Sample the official splits. Train and validate on separate subsets of the training release, and test on the official test release. Images are grayscale.",
    "energy": "Use 24 preceding readings to forecast the mean over the target window. Split chronologically with gaps to avoid shared raw readings across partitions.",
    "spike": "Use 24 preceding readings and forecast the upper-tail event in the following reading. Derive the cutoff from training values, and use purged chronological splits.",
    "shop": "Drop PageValues, deduplicate exact rows, and hold out returning visitors. This is a visitor-type shift evaluation, without individual shopper IDs.",
}
completed = []
rows = []
for study in studies:
    key = study["id"]
    folder = ROOT / key
    path = folder / "metrics.json"
    if not path.is_file():
        continue
    result = json.loads(path.read_text(encoding="utf8"))
    a, b = result["baseline"], result["deep"]
    data = result["dataset"]
    assert result["study"] == study and b["parameters"] >= 100000
    assert data["missing_after_imputation"] == 0
    for arm in (a, b):
        for value in arm["test"].values():
            if isinstance(value, (int, float)):
                assert math.isfinite(value)
        cm = arm["test"].get("confusion")
        if cm:
            assert sum(map(sum, cm)) == data["partitions"]["test"]["rows"]
    primary = "rmse" if is_regression(study) else "f1"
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
            protocols[study["dataset"]] if study.get("setting") != "different_wilderness" else "Hold out a whole wilderness area in accordance with the protocol above.",
            "",
            f"The prepared dataset contains {data['rows']:,} examples and {data['features']:,} model inputs. "
            f"The three partitions use {sum(v['rows'] for v in data['partitions'].values()):,} examples. "
            f"The prepared matrix contained {data['missing_cells_before_imputation']:,} missing values before training-set mean imputation and {data['missing_after_imputation']:,} afterward.",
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
    delta = b["test"][primary] - a["test"][primary]
    gain = -delta if primary == "rmse" else delta
    speed = b["training_seconds"] / max(a["training_seconds"], 1e-9)
    outcome = "improved" if gain > 1e-9 else "declined" if gain < -1e-9 else "was unchanged"
    gap = b["test"][primary] - b["train"][primary] if primary == "rmse" else b["train"][primary] - b["test"][primary]
    direction = "worse" if gap > 0 else "better"
    gap_note = f"The neural held-out score was {abs(gap):.3f} {direction} than its training score."
    if abs(gap) < .0005:
        gap_note = "The neural training and test scores were within 0.0005 of one another."
    if data["partitions"]["test"]["rows"] < 150:
        gap_note += " The small held-out cohort makes that estimate sensitive to a few examples."
    report.extend(
        [
            "",
            f"Held-out {primary.upper()} {outcome} ({a['test'][primary]:.4f} to {b['test'][primary]:.4f}). The neural fit took {speed:.1f} times the baseline fit time.",
            "",
            f"Train, validation and test {primary.upper()} for the baseline are {a['train'][primary]:.3f}, {a['validation'][primary]:.3f} and {a['test'][primary]:.3f}. The corresponding neural scores are {b['train'][primary]:.3f}, {b['validation'][primary]:.3f} and {b['test'][primary]:.3f}. Train-to-test deterioration may reflect overfitting, cohort shift, or both.",
            "",
            "This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.",
            "",
            "## Reproduce",
            "",
            f"`python train.py {key}` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.",
            "",
            "Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.",
        ]
    )
    if study["dataset"] in ("ecg",):
        report.extend(["", "ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation."])
    tree_path = folder / "tree-baseline.json"
    tree = None
    if tree_path.is_file():
        tree = json.loads(tree_path.read_text(encoding="utf8"))
        report.extend(["", "## Additional comparator", "", "Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).", "", f"Held-out {primary.upper()} was {tree['test'][primary]:.4f} for the tree and {b['test'][primary]:.4f} for the neural model."])
    (folder / "README.md").write_text("\n".join(report) + "\n", encoding="utf8")
    tree_score = tree["test"][primary] if tree else None
    tree_cell = f"{tree_score:.3f}" if tree else ""
    summary.append(
        f"| {study['name']} | [{study['title']}]({key}/README.md) | {primary.upper()} | {a['test'][primary]:.3f} | {tree_cell} | {b['test'][primary]:.3f} |"
    )
    rows.append(dict(
        lead_id=key, professor=study["name"], study=study["title"], paper=study["selected"][1],
        dataset=data["source"], primary_metric=primary, baseline=a["test"][primary],
        boosted_tree=tree_score, neural=b["test"][primary], relative_improvement_pct=(
            100 * gain / abs(a["test"][primary]) if a["test"][primary] else None),
        test_rows=data["partitions"]["test"]["rows"], neural_parameters=b["parameters"],
        neural_fit_seconds=b["training_seconds"], neural_test_batch_seconds=b["batch_inference_seconds"],
        neural_peak_process_mib=b["process_peak_mib"], report=f"{key}/README.md", metrics=f"{key}/metrics.json",
    ))
    completed.append((study, path))
if len(completed) != len(studies):
    missing = {s["id"] for s in studies} - {s["id"] for s, _ in completed}
    raise SystemExit("Incomplete runs: " + ", ".join(sorted(missing)))
with (ROOT / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
summary.extend([
    "",
    "[Download the consolidated results](results.csv). Each study links to its full metrics, dataset details, and research references.",
    "",
    "Run all experiments with python run_batch.py, or use python train.py followed by the lead ID for a single run. Run python tree_baseline.py to reproduce the additional tabular comparisons. The data loaders expect the datasets directory alongside real-data-projects.",
    "",
    "These are original public-data experiments motivated by the cited works. Several use proxy tasks, as described in the linked reports. Model selection used validation data, with one final held-out split per study.",
])
(ROOT / "README.md").write_text("\n".join(summary) + "\n", encoding="utf8")
print(
    f"Verified {len(completed)} studies, and metric files."
)
