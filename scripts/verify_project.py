"""Verify that every deliverable exists AND actually works.

    python scripts/verify_project.py

The distinction this script enforces: a file existing is not evidence that it
works. So it opens the Word document and counts its sections, opens the PDF and
searches its text, counts the slides in the PowerPoint, loads the model and
makes a real prediction, imports the dashboard's helpers, and re-hashes the raw
data to prove nothing modified it.

Exit code 0 means every check passed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from road_safety.config import get_config, resolve_path  # noqa: E402

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"


@dataclass
class Report:
    results: List[Tuple[str, str, str, str]] = field(default_factory=list)

    def add(self, group: str, name: str, status: str, detail: str = "") -> None:
        self.results.append((group, name, status, detail))
        symbol = {"PASS": "  [OK]  ", "FAIL": "  [FAIL]", "WARN": "  [WARN]"}[status]
        print(f"{symbol} {name}" + (f"  -  {detail}" if detail else ""), flush=True)

    def check(self, group: str, name: str, test: Callable[[], Tuple[bool, str]],
              fatal: bool = True) -> bool:
        try:
            ok, detail = test()
        except Exception as error:  # noqa: BLE001 - report, never crash the run
            self.add(group, name, FAIL if fatal else WARN, f"{type(error).__name__}: {error}")
            return False
        self.add(group, name, PASS if ok else (FAIL if fatal else WARN), detail)
        return ok

    @property
    def failures(self) -> int:
        return sum(1 for *_, status, _ in self.results if status == FAIL)

    @property
    def warnings(self) -> int:
        return sum(1 for *_, status, _ in self.results if status == WARN)

    @property
    def passes(self) -> int:
        return sum(1 for *_, status, _ in self.results if status == PASS)


def banner(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}", flush=True)


def exists(relative: str, minimum_bytes: int = 1) -> Callable[[], Tuple[bool, str]]:
    def test() -> Tuple[bool, str]:
        path = resolve_path(relative)
        if not path.exists():
            return False, "not found"
        size = path.stat().st_size if path.is_file() else 0
        if path.is_file() and size < minimum_bytes:
            return False, f"only {size} bytes"
        return True, f"{size / 1024:.0f} KB" if path.is_file() else "directory"
    return test


def main() -> int:
    report = Report()
    cfg = get_config()

    print("=" * 78)
    print("PROJECT VERIFICATION")
    print(f"Root: {PROJECT_ROOT}")
    print("=" * 78)

    # ---------------------------------------------------------------- 1
    banner("1. Environment and configuration")
    report.check("env", "Python is 3.10 or newer",
                 lambda: (sys.version_info >= (3, 10), sys.version.split()[0]))
    for module in ("pandas", "numpy", "sklearn", "matplotlib", "plotly", "streamlit",
                   "joblib", "docx", "pptx", "reportlab", "pytest", "yaml"):
        report.check("env", f"import {module}",
                     lambda m=module: (True, importlib.import_module(m).__version__
                                       if hasattr(importlib.import_module(m), "__version__")
                                       else "ok"))
    report.check("env", "config/config.yaml loads", exists("config/config.yaml"))
    report.check("env", "Project root is discoverable from any directory",
                 lambda: (resolve_path("config/config.yaml").is_file(), str(PROJECT_ROOT)))

    # ---------------------------------------------------------------- 2
    banner("2. Raw data and provenance")
    dataset = cfg["dataset"]
    for table in dataset["tables"]:
        for year in dataset["years"]:
            name = f"dft-road-casualty-statistics-{table}-{year}.csv"
            report.check("data", f"raw/{name}", exists(f"data/raw/{name}", 1_000_000))
    report.check("data", "data/raw/MANIFEST.json", exists("data/raw/MANIFEST.json", 500))

    def manifest_check() -> Tuple[bool, str]:
        manifest = json.loads(resolve_path("data/raw/MANIFEST.json").read_text(encoding="utf-8"))
        totals = manifest["totals"]
        rows = totals["casualty_rows"]
        return rows > 50_000, (f"{rows:,} casualty rows (requirement: >50,000); "
                               f"{totals['files']} files, {totals['bytes'] / 1e6:.1f} MB")
    report.check("data", "Row-count requirement met", manifest_check)

    def raw_unchanged() -> Tuple[bool, str]:
        """Re-hash every raw file and compare with the manifest."""
        manifest = json.loads(resolve_path("data/raw/MANIFEST.json").read_text(encoding="utf-8"))
        mismatched = []
        for record in manifest["files"]:
            path = resolve_path("data/raw", record["filename"])
            if not path.is_file():
                mismatched.append(f"{record['filename']} missing")
                continue
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != record["sha256"]:
                mismatched.append(record["filename"])
        if mismatched:
            return False, f"{len(mismatched)} file(s) changed: {mismatched[:3]}"
        return True, f"all {len(manifest['files'])} SHA-256 checksums match the manifest"
    report.check("data", "RAW DATA IS UNCHANGED", raw_unchanged)

    report.check("data", "Official code lookup built",
                 lambda: (len(pd.read_csv(resolve_path(cfg["files"]["code_lookup"]))) > 1000,
                          f"{len(pd.read_csv(resolve_path(cfg['files']['code_lookup']))):,} "
                          "code definitions"))

    # ---------------------------------------------------------------- 3
    banner("3. Derived datasets")
    from road_safety import data_loader, data_quality as dq, data_validation as dv

    report.check("derived", "data/interim/analysis_raw.parquet",
                 exists(cfg["files"]["analysis_raw"], 1_000_000))
    report.check("derived", "data/processed/analysis_clean.parquet",
                 exists(cfg["files"]["analysis_clean"], 1_000_000))

    clean: Optional[pd.DataFrame] = None
    raw: Optional[pd.DataFrame] = None
    try:
        raw = data_loader.load_analysis_raw()
        clean = data_loader.load_analysis_clean()
    except FileNotFoundError as error:
        report.add("derived", "Load the derived datasets", FAIL, str(error))

    if clean is not None and raw is not None:
        report.check("derived", "No casualty was lost during cleaning",
                     lambda: (len(clean) == len(raw), f"{len(raw):,} in, {len(clean):,} out"))
        report.check("derived", "Every hidden sentinel was converted",
                     lambda: (int(dq.sentinel_missing_report(clean)["sentinel"].sum()) == 0,
                              f"{int(dq.sentinel_missing_report(clean)['sentinel'].sum())} "
                              "sentinel cells remain"))
        report.check("derived", "Cleaned data passes full validation",
                     lambda: (dv.validate_all(clean, stage="clean").ok,
                              dv.validate_all(clean, stage="clean").summary()))
        report.check("derived", "Target is binary with no missing values",
                     lambda: (set(clean["is_ksi"].unique()) <= {0, 1}
                              and clean["is_ksi"].notna().all(),
                              f"{int(clean['is_ksi'].sum()):,} positive "
                              f"({clean['is_ksi'].mean() * 100:.2f}%)"))
        report.check("derived", "Dates were parsed to a real datetime type",
                     lambda: (pd.api.types.is_datetime64_any_dtype(clean["collision_date"]),
                              str(clean["collision_date"].dtype)))
        report.check("derived", "Negative longitudes survived cleaning",
                     lambda: (int((pd.to_numeric(clean["longitude"], errors="coerce") < 0).sum()) > 0,
                              f"{int((pd.to_numeric(clean['longitude'], errors='coerce') < 0).sum()):,} "
                              "rows west of Greenwich preserved"))

        def cyclists_kept() -> Tuple[bool, str]:
            age = pd.to_numeric(clean["age_of_driver"], errors="coerce")
            vtype = pd.to_numeric(clean["vehicle_type"], errors="coerce")
            kept = int(((age < 16) & (vtype.isin([1, 33]))).sum())
            motor = int(((age < 16) & (~vtype.isin([1, 16, 22, 33, 90]))).sum())
            return kept > 0 and motor == 0, (f"{kept:,} under-16 cyclists/e-scooter riders "
                                             f"kept; {motor} invalid motor-vehicle drivers remain")
        report.check("derived", "Vehicle-aware age rule worked", cyclists_kept)

    report.check("derived", "Cleaning log", exists(cfg["files"]["cleaning_log"], 500))

    def log_quality() -> Tuple[bool, str]:
        log = pd.read_csv(resolve_path(cfg["files"]["cleaning_log"]))
        justified = (log["justification"].astype(str).str.len() > 20).all()
        return justified, (f"{len(log)} transformations, "
                           f"{int(log['cells_changed'].sum()):,} cells changed, "
                           f"{int(log['rows_removed'].sum())} rows removed; "
                           f"all justified: {justified}")
    report.check("derived", "Every transformation carries a justification", log_quality)

    # ---------------------------------------------------------------- 4
    banner("4. Outputs: figures, tables, metrics")
    required_figures = [
        ("02_area_monthly_severity.png", "Area plot"),
        ("03_histogram_casualty_age.png", "Histogram"),
        ("04_bar_ksi_rate_by_casualty_type.png", "Bar chart"),
        ("05_pie_casualty_class.png", "Pie chart"),
        ("06_box_age_by_class.png", "Box plot"),
        ("07_scatter_district_volume_vs_ksi.png", "Scatter plot"),
        ("08_bubble_hourly_ksi.png", "Bubble plot"),
        ("09_line_monthly_ksi_rate.png", "Line plot"),
    ]
    for filename, chart_type in required_figures:
        report.check("outputs", f"{chart_type}: {filename}",
                     exists(f"outputs/figures/{filename}", 10_000))
    for extra in ("01_missingness_raw.png", "10_target_balance.png",
                  "11_correlation_heatmap.png", "12_confusion_matrix_test.png",
                  "13_roc_curve_test.png", "14_feature_importance.png"):
        report.check("outputs", f"figure {extra}", exists(f"outputs/figures/{extra}", 5_000),
                     fatal=False)
    for table in ("quality_before_after", "raw_missing_report", "raw_domain_issues",
                  "model_comparison_validation", "model_vs_baseline_test",
                  "feature_importance", "split_sizes", "excluded_columns"):
        report.check("outputs", f"table {table}.csv", exists(f"outputs/tables/{table}.csv", 50))
    report.check("outputs", "metrics/model_metrics.json",
                 exists("outputs/metrics/model_metrics.json", 200))

    # ---------------------------------------------------------------- 5
    banner("5. Model: loads, predicts, and does not leak")
    from road_safety import modeling, preprocessing as pp

    report.check("model", "models/ksi_pipeline.joblib",
                 exists(cfg["files"]["model_pipeline"], 10_000))
    report.check("model", "models/ksi_pipeline_metadata.json",
                 exists(cfg["files"]["model_metadata"], 200))

    pipeline = metadata = None
    try:
        pipeline = modeling.load_pipeline()
        metadata = modeling.load_metadata()
        report.add("model", "Pipeline loads from disk", PASS,
                   f"{metadata.get('model_name')} with "
                   f"{metadata['features']['n_features_in']} features")
    except Exception as error:  # noqa: BLE001
        report.add("model", "Pipeline loads from disk", FAIL, str(error))

    if pipeline is not None and metadata is not None:
        features = metadata["features"]

        report.check("model", "No leaking column reached the feature list",
                     lambda: (dv.validate_no_leakage(
                         [*features["numeric"], *features["categorical"],
                          *features["binary"]]).ok, "leakage assertion holds"))

        def real_prediction() -> Tuple[bool, str]:
            """A genuine prediction on a high-risk and a low-risk input."""
            high = modeling.build_input_frame(
                {"age_of_casualty": 82, "speed_limit": 70, "casualty_type": "0",
                 "casualty_class": "3", "light_conditions": "6",
                 "is_unprotected_casualty": 1, "is_pedestrian": 1,
                 "is_high_speed_road": 1, "is_elderly_casualty": 1},
                features)
            low = modeling.build_input_frame(
                {"age_of_casualty": 30, "speed_limit": 20, "casualty_type": "9",
                 "casualty_class": "1", "light_conditions": "1",
                 "is_unprotected_casualty": 0, "is_pedestrian": 0,
                 "is_high_speed_road": 0, "is_elderly_casualty": 0},
                features)
            high_prediction = modeling.predict_one(pipeline, high)
            low_prediction = modeling.predict_one(pipeline, low)
            if high_prediction.probability_ksi is None:
                return False, "no probability returned"
            sensible = high_prediction.probability_ksi > low_prediction.probability_ksi
            return sensible, (f"elderly pedestrian at 70mph in the dark: "
                              f"{high_prediction.probability_ksi:.3f}; "
                              f"young car driver at 20mph in daylight: "
                              f"{low_prediction.probability_ksi:.3f}")
        report.check("model", "Produces a genuine, responsive prediction", real_prediction)

        def output_shape() -> Tuple[bool, str]:
            if clean is None:
                return False, "cleaned data unavailable"
            spec = pp.FeatureSpec(features["numeric"], features["categorical"],
                                  features["binary"])
            frame = pp.prepare_model_frame(clean.head(250), spec)
            output = modeling.predict_batch(pipeline, frame)
            ok = (len(output) == 250
                  and set(output["predicted_class"].unique()) <= {0, 1}
                  and output["probability_ksi"].between(0, 1).all())
            return ok, f"250 rows scored; probabilities within [0, 1]"
        report.check("model", "Batch prediction returns the expected shape and type",
                     output_shape)

        def sparse_input() -> Tuple[bool, str]:
            """Most dashboard users supply only a handful of the 72 features."""
            frame = modeling.build_input_frame({"age_of_casualty": 45}, features)
            prediction = modeling.predict_one(pipeline, frame)
            return prediction.predicted_class in {0, 1}, \
                f"one input, {frame.isna().sum().sum()} imputed; prediction succeeded"
        report.check("model", "Handles a sparse input via the fitted imputers", sparse_input)

        def metrics_honest() -> Tuple[bool, str]:
            payload = json.loads(resolve_path("outputs/metrics/model_metrics.json")
                                 .read_text(encoding="utf-8"))
            test = payload["test"]
            base = payload["test_baseline"]
            better = (test["roc_auc"] > base["roc_auc"]
                      and test["recall_ksi"] > base["recall_ksi"])
            return better, (f"test ROC-AUC {test['roc_auc']:.4f} vs baseline "
                            f"{base['roc_auc']:.4f}; recall {test['recall_ksi']:.4f} vs "
                            f"{base['recall_ksi']:.4f}")
        report.check("model", "Model genuinely beats the baseline", metrics_honest)

    # ---------------------------------------------------------------- 6
    banner("6. Dashboard")
    report.check("dashboard", "dashboard/app.py", exists("dashboard/app.py", 5_000))

    def dashboard_helpers() -> Tuple[bool, str]:
        """The dashboard has no arithmetic of its own; verify what it calls."""
        from road_safety import visualization as viz

        if clean is None:
            return False, "cleaned data unavailable"
        viz.apply_theme()
        counts = viz.monthly_severity_counts(clean)
        hourly = viz.hourly_profile(clean)
        districts = viz.district_summary(clean)
        rates = viz.ksi_rate_by(clean, "casualty_type", data_loader.label_maps()["casualty_type"])
        ok = all(len(frame) > 0 for frame in (counts, hourly, districts, rates))
        return ok, (f"{len(counts)} months, {len(hourly)} hour/class rows, "
                    f"{len(districts)} districts, {len(rates)} casualty types")
    report.check("dashboard", "Every aggregation the dashboard calls works",
                 dashboard_helpers)

    def dashboard_empty_state() -> Tuple[bool, str]:
        """Filters can produce an empty frame; that must not raise."""
        from road_safety import visualization as viz

        if clean is None:
            return False, "cleaned data unavailable"
        empty = clean.iloc[0:0]
        viz.monthly_severity_counts(empty)
        viz.age_distribution(empty)
        viz.hourly_profile(empty)
        viz.class_share(empty)
        return True, "aggregations return empty frames rather than raising"
    report.check("dashboard", "Handles an empty filter selection", dashboard_empty_state)

    def dashboard_syntax() -> Tuple[bool, str]:
        import ast

        source = resolve_path("dashboard/app.py").read_text(encoding="utf-8")
        ast.parse(source)
        pages = source.count('elif page == PAGES[')
        return pages >= 5, f"parses cleanly; {pages + 1} pages defined"
    report.check("dashboard", "app.py parses and defines its pages", dashboard_syntax)

    # ---------------------------------------------------------------- 7
    banner("7. Report")
    report.check("report", "reports/phase1_report.docx",
                 exists("reports/phase1_report.docx", 50_000))
    report.check("report", "reports/phase1_report.pdf",
                 exists("reports/phase1_report.pdf", 50_000))

    REQUIRED_SECTIONS = [
        "Project Title", "Problem Statement", "Dataset Description", "Project Objective",
        "Exploratory Data Analysis", "Expected Challenges", "How We Will Address",
    ]

    def docx_sections() -> Tuple[bool, str]:
        from docx import Document

        document = Document(resolve_path("reports/phase1_report.docx"))
        text = "\n".join(p.text for p in document.paragraphs)
        missing = [s for s in REQUIRED_SECTIONS if s not in text]
        return not missing, (f"all 7 sections present; {len(document.tables)} tables, "
                             f"{len(document.inline_shapes)} images"
                             if not missing else f"missing: {missing}")
    report.check("report", "Word report contains all seven required sections", docx_sections)

    def pdf_sections() -> Tuple[bool, str]:
        from pypdf import PdfReader

        reader = PdfReader(resolve_path("reports/phase1_report.pdf"))
        text = "".join((page.extract_text() or "") for page in reader.pages)
        missing = [s for s in REQUIRED_SECTIONS if s not in text]
        pages = len(reader.pages)
        if missing:
            return False, f"missing: {missing}"
        if pages < 3:
            return False, f"only {pages} pages (minimum 2-3 required)"
        return True, f"all 7 sections present across {pages} pages"
    report.check("report", "PDF report opens and contains all seven sections", pdf_sections)

    # ---------------------------------------------------------------- 8
    banner("8. Presentation")
    report.check("presentation", "presentation/CET341_Project_Presentation.pptx",
                 exists("presentation/CET341_Project_Presentation.pptx", 20_000))
    report.check("presentation", "presentation/speaker_notes.md",
                 exists("presentation/speaker_notes.md", 5_000))

    def slide_count() -> Tuple[bool, str]:
        from pptx import Presentation

        presentation = Presentation(
            resolve_path("presentation/CET341_Project_Presentation.pptx"))
        count = len(presentation.slides)
        return count == 8, f"{count} slides (exactly 8 required)"
    report.check("presentation", "Contains exactly eight slides", slide_count)

    def slide_content() -> Tuple[bool, str]:
        from pptx import Presentation

        presentation = Presentation(
            resolve_path("presentation/CET341_Project_Presentation.pptx"))
        texts = []
        for slide in presentation.slides:
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        parts.extend(cell.text for cell in row.cells)
            texts.append(" ".join(parts))
        combined = " ".join(texts)
        topics = {
            "project title": "Road Casualties" in combined,
            "problem statement": "problem" in combined.lower(),
            "dataset": "STATS19" in combined or "dataset" in combined.lower(),
            "EDA findings": "findings" in combined.lower(),
            "challenges": "Confirmed" in combined,
            "cleaning plan": "clean" in combined.lower(),
            "model results": "ROC-AUC" in combined,
            "conclusions": "Limitations" in combined,
        }
        missing = [k for k, v in topics.items() if not v]
        empty = [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 80]
        if missing:
            return False, f"topics not found: {missing}"
        if empty:
            return False, f"slide(s) with almost no text: {empty}"
        return True, "all required topics present; no empty slides"
    report.check("presentation", "Covers every required topic", slide_content)

    def name_placeholders() -> Tuple[bool, str]:
        from pptx import Presentation

        presentation = Presentation(
            resolve_path("presentation/CET341_Project_Presentation.pptx"))
        text = " ".join(shape.text_frame.text for shape in presentation.slides[0].shapes
                        if shape.has_text_frame)
        count = text.count("[Student name]")
        return count == 0, (f"{count} name placeholder(s) still on slide 1 - "
                            "the team must replace these before submitting")
    report.check("presentation", "Team names have been filled in", name_placeholders,
                 fatal=False)

    # ---------------------------------------------------------------- 9
    banner("9. Documentation")
    for document, minimum in [
        ("README.md", 5_000),
        ("docs/DATASET_DICTIONARY.md", 20_000),
        ("docs/DATASET_SELECTION.md", 5_000),
        ("docs/DATA_QUALITY_REPORT.md", 5_000),
        ("docs/MODEL_CARD.md", 3_000),
        ("docs/INSTRUCTOR_REQUIREMENTS_CHECKLIST.md", 3_000),
        ("docs/REPRODUCIBILITY.md", 2_000),
        ("requirements.txt", 200),
        ("LICENSE", 500),
        (".gitignore", 200),
    ]:
        report.check("docs", document, exists(document, minimum))

    def dictionary_covers_every_column() -> Tuple[bool, str]:
        if raw is None:
            return False, "raw data unavailable"
        text = resolve_path("docs/DATASET_DICTIONARY.md").read_text(encoding="utf-8")
        missing = [c for c in raw.columns if f"`{c}`" not in text]
        return not missing, (f"all {len(raw.columns)} original columns documented"
                             if not missing else f"{len(missing)} undocumented: {missing[:5]}")
    report.check("docs", "Dictionary documents every original column",
                 dictionary_covers_every_column)

    # ---------------------------------------------------------------- 10
    banner("10. Tests")

    def run_tests() -> Tuple[bool, str]:
        import subprocess

        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=1800,
        )
        tail = [line for line in result.stdout.strip().splitlines() if line.strip()]
        summary = tail[-1] if tail else "no output"
        return result.returncode == 0, summary
    report.check("tests", "Full pytest suite passes", run_tests)

    # ---------------------------------------------------------------- 11
    banner("11. Git hygiene")

    def git_status() -> Tuple[bool, str]:
        import subprocess

        result = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                                cwd=PROJECT_ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            return False, "not a git repository"
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
        commits = subprocess.run(["git", "rev-list", "--count", "HEAD"],
                                 cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
        return True, f"branch '{branch}', {commits} commit(s)"
    report.check("git", "Repository initialised", git_status, fatal=False)

    def nothing_large_tracked() -> Tuple[bool, str]:
        import subprocess

        result = subprocess.run(["git", "ls-files"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True)
        if result.returncode != 0:
            return False, "could not list tracked files"
        tracked = [f for f in result.stdout.splitlines() if f.strip()]
        offenders = [f for f in tracked
                     if f.startswith("data/raw/") and f.endswith(".csv")]
        offenders += [f for f in tracked if f.startswith(".venv/")]
        offenders += [f for f in tracked if f.endswith(".env")]
        if offenders:
            return False, f"{len(offenders)} file(s) that should be ignored: {offenders[:3]}"
        return True, f"{len(tracked)} tracked file(s); no raw CSVs, venv or secrets"
    report.check("git", "No raw data, virtualenv or secrets are tracked",
                 nothing_large_tracked, fatal=False)

    # ---------------------------------------------------------------- summary
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    groups: dict[str, list] = {}
    for group, name, status, detail in report.results:
        groups.setdefault(group, []).append(status)
    for group, statuses in groups.items():
        passed = statuses.count(PASS)
        print(f"  {group:<14} {passed}/{len(statuses)} passed"
              + (f", {statuses.count(FAIL)} FAILED" if FAIL in statuses else "")
              + (f", {statuses.count(WARN)} warning(s)" if WARN in statuses else ""))

    print(f"\n  TOTAL: {report.passes} passed, {report.failures} failed, "
          f"{report.warnings} warning(s)")

    if report.failures:
        print("\n  FAILURES:")
        for group, name, status, detail in report.results:
            if status == FAIL:
                print(f"    - [{group}] {name}: {detail}")
    if report.warnings:
        print("\n  WARNINGS (not blocking, but worth acting on):")
        for group, name, status, detail in report.results:
            if status == WARN:
                print(f"    - [{group}] {name}: {detail}")

    print("\n" + ("  PROJECT VERIFIED." if not report.failures
                  else "  VERIFICATION FAILED - see the failures above."))
    print("=" * 78)
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
