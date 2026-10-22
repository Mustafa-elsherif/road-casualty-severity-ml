"""Run the whole data pipeline end to end.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --quick    # 20k rows per year, for a smoke test

Stages
------
1. Load the three raw STATS19 tables and merge them to casualty level.
2. Validate the merged data and write the quality audit for the raw state.
3. Clean it, logging every transformation.
4. Engineer features.
5. Validate again and write the quality audit for the cleaned state.
6. Train and compare the candidate models; save the best pipeline.
7. Write every figure, table and metric used by the report and dashboard.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # no GUI needed when running as a script

import pandas as pd  # noqa: E402

from road_safety import cleaning, data_loader, data_quality as dq  # noqa: E402
from road_safety import data_validation as dv  # noqa: E402
from road_safety import evaluation, feature_engineering, modeling, preprocessing  # noqa: E402
from road_safety import visualization as viz  # noqa: E402
from road_safety.config import cfg_path, get_config, resolve_path  # noqa: E402


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}", flush=True)


def write_table(frame: pd.DataFrame, name: str) -> Path:
    path = resolve_path("outputs/tables", f"{name}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"  table  -> {path.relative_to(PROJECT_ROOT)}  ({len(frame):,} rows)")
    return path


def save_fig(fig, name: str) -> Path:
    path = viz.save_figure(fig, name)
    matplotlib.pyplot.close(fig)
    print(f"  figure -> {path.relative_to(PROJECT_ROOT)}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Read only 20,000 rows per year (smoke test; not for reported results).")
    parser.add_argument("--skip-model", action="store_true",
                        help="Run the cleaning stages only.")
    args = parser.parse_args()

    started = time.time()
    cfg = get_config()
    nrows = 20_000 if args.quick else None
    viz.apply_theme()

    # -- 1. Load and merge ---------------------------------------------------
    banner("STAGE 1  Load the raw STATS19 tables and merge to casualty level")
    raw = data_loader.build_analysis_dataset(nrows=nrows)
    print(f"  merged dataset: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    data_loader.save_parquet(raw, cfg_path("analysis_raw"))
    print(f"  saved -> {cfg_path('analysis_raw').relative_to(PROJECT_ROOT)}")

    # -- 2. Audit the raw state ---------------------------------------------
    banner("STAGE 2  Validate and audit the RAW data")
    raw_validation = dv.validate_all(raw, stage="raw", complete_dataset=not args.quick)
    print(raw_validation.report())

    raw_missing = dq.sentinel_missing_report(raw)
    raw_scorecard = dq.quality_scorecard(raw)
    write_table(dq.overview(raw), "raw_column_overview")
    write_table(raw_missing, "raw_missing_report")
    write_table(dq.duplicate_report(raw), "raw_duplicate_report")
    write_table(dq.dtype_report(raw), "raw_dtype_issues")
    write_table(dq.cardinality_report(raw), "raw_cardinality_report")
    write_table(dq.constant_and_redundant_report(raw), "raw_constant_columns")
    write_table(dq.outlier_report(raw), "raw_outlier_report")
    write_table(dq.invalid_code_report(raw, data_loader.label_maps()), "raw_invalid_codes")
    write_table(dq.text_consistency_report(raw), "raw_text_consistency")
    write_table(dq.domain_issue_report(raw), "raw_domain_issues")
    write_table(raw_scorecard, "raw_quality_scorecard")
    save_fig(viz.plot_missingness(raw_missing), "01_missingness_raw")

    # -- 3. Clean ------------------------------------------------------------
    banner("STAGE 3  Clean the data")
    clean, log = cleaning.clean_dataset(raw)
    print(f"  {log.summary()}")
    print(f"  cleaned dataset: {clean.shape[0]:,} rows x {clean.shape[1]} columns")
    log_frame = log.to_frame()
    log_path = cfg_path("cleaning_log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_frame.to_csv(log_path, index=False)
    print(f"  cleaning log -> {log_path.relative_to(PROJECT_ROOT)}  ({len(log_frame)} entries)")

    # -- 4. Engineer features ----------------------------------------------
    banner("STAGE 4  Engineer features")
    featured = feature_engineering.engineer_features(clean)
    added = feature_engineering.new_feature_names(clean, featured)
    print(f"  added {len(added)} engineered feature(s): {', '.join(added[:8])}...")
    data_loader.save_parquet(featured, cfg_path("analysis_clean"))
    print(f"  saved -> {cfg_path('analysis_clean').relative_to(PROJECT_ROOT)}")
    featured.head(2000).to_csv(resolve_path("outputs/cleaned_data", "sample_cleaned_2000.csv"),
                               index=False)

    # -- 5. Audit the cleaned state ----------------------------------------
    banner("STAGE 5  Validate and audit the CLEANED data")
    clean_validation = dv.validate_all(featured, stage="clean", complete_dataset=not args.quick)
    print(clean_validation.report())

    clean_missing = dq.sentinel_missing_report(featured)
    clean_scorecard = dq.quality_scorecard(featured)
    comparison = dq.compare_scorecards(raw_scorecard, clean_scorecard)
    write_table(clean_missing, "clean_missing_report")
    write_table(clean_scorecard, "clean_quality_scorecard")
    write_table(comparison, "quality_before_after")
    write_table(dq.domain_issue_report(featured), "clean_domain_issues")
    write_table(dq.target_balance_report(featured, "is_ksi"), "target_balance")
    print("\n  Before / after quality comparison:")
    print(comparison.to_string(index=False))

    # -- 6. Charts ----------------------------------------------------------
    banner("STAGE 6  Build the eight required chart types and supporting figures")
    labels = data_loader.label_maps()
    save_fig(viz.plot_area_monthly_severity(viz.monthly_severity_counts(featured)),
             "02_area_monthly_severity")
    save_fig(viz.plot_histogram_age(viz.age_distribution(featured)),
             "03_histogram_casualty_age")
    save_fig(
        viz.plot_bar_ksi_rate(
            viz.ksi_rate_by(featured, "casualty_type", labels["casualty_type"], top_n=12),
            "Serious-injury rate by type of road user involved",
            "Casualty type",
        ),
        "04_bar_ksi_rate_by_casualty_type",
    )
    save_fig(viz.plot_pie_class_share(viz.class_share(featured)), "05_pie_casualty_class")
    save_fig(viz.plot_box_age_by_class(viz.age_by_class(featured)), "06_box_age_by_class")
    save_fig(viz.plot_scatter_district(viz.district_summary(featured)),
             "07_scatter_district_volume_vs_ksi")
    save_fig(viz.plot_bubble_hourly(viz.hourly_profile(featured)), "08_bubble_hourly_ksi")
    save_fig(viz.plot_line_monthly_ksi_rate(viz.monthly_ksi_rate(featured)),
             "09_line_monthly_ksi_rate")
    save_fig(viz.plot_target_balance(featured), "10_target_balance")
    save_fig(
        viz.plot_correlation_heatmap(
            featured,
            ["age_of_casualty", "age_of_driver", "age_of_vehicle", "engine_capacity_cc",
             "speed_limit", "number_of_vehicles", "number_of_casualties",
             "collision_hour", "casualty_imd_decile", "is_ksi"],
        ),
        "11_correlation_heatmap",
    )
    write_table(viz.monthly_severity_counts(featured).reset_index(), "monthly_severity_counts")
    write_table(viz.ksi_rate_by(featured, "casualty_type", labels["casualty_type"], top_n=24),
                "ksi_rate_by_casualty_type")
    write_table(viz.district_summary(featured), "district_summary")
    write_table(viz.hourly_profile(featured), "hourly_profile")
    write_table(viz.monthly_ksi_rate(featured), "monthly_ksi_rate")

    if args.skip_model:
        print(f"\nDone (model stage skipped) in {time.time() - started:.1f}s")
        return 0

    # -- 7. Model -----------------------------------------------------------
    banner("STAGE 7  Train, compare and save the prediction pipeline")
    spec = preprocessing.build_feature_spec(featured)
    print(f"  features: {len(spec.numeric)} numeric, {len(spec.categorical)} categorical, "
          f"{len(spec.binary)} binary  (total {len(spec.all_features)})")
    write_table(spec.describe(), "feature_spec")
    write_table(
        pd.DataFrame(
            sorted(preprocessing.excluded_columns().items()),
            columns=["column", "reason_for_exclusion"],
        ),
        "excluded_columns",
    )

    X = preprocessing.prepare_model_frame(featured, spec)
    y = featured[cfg["target"]["name"]].astype(int)
    splits = preprocessing.split_data(X, y)
    print("\n  Split sizes:")
    print(splits.sizes().to_string(index=False))
    write_table(splits.sizes(), "split_sizes")

    results, fitted = {}, {}
    for name, pipeline in modeling.build_candidates(spec).items():
        print(f"\n  Fitting: {name}")
        tick = time.time()
        modeling.fit_model(pipeline, splits.X_train, splits.y_train)
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
        results[name] = metrics
        fitted[name] = pipeline
        print(f"    fitted in {time.time() - tick:.1f}s | "
              f"val ROC-AUC {metrics['roc_auc']} | recall {metrics['recall_ksi']:.3f} | "
              f"F1 {metrics['f1_ksi']:.3f}")

    comparison_table = evaluation.metrics_table(results)
    print("\n  Validation-set comparison:")
    print(comparison_table.to_string(index=False))
    write_table(comparison_table, "model_comparison_validation")

    scored = {k: v for k, v in results.items() if v.get("roc_auc") is not None}
    best_name = max(scored, key=lambda k: scored[k]["roc_auc"])
    best = fitted[best_name]
    print(f"\n  Selected model: {best_name} (highest validation ROC-AUC)")

    threshold, best_f1 = evaluation.best_threshold_by_f1(best, splits.X_val, splits.y_val)
    print(f"  Threshold tuned on the VALIDATION split: {threshold:.3f} (val F1 {best_f1:.4f})")

    banner("STAGE 8  Final evaluation on the held-out TEST split (used once)")
    test_metrics = evaluation.evaluate_classifier(best, splits.X_test, splits.y_test,
                                                  threshold=threshold)
    baseline_test = evaluation.evaluate_classifier(fitted["Baseline (majority class)"],
                                                   splits.X_test, splits.y_test)
    print(evaluation.classification_text(best, splits.X_test, splits.y_test, threshold))
    improvement = evaluation.improvement_over_baseline(test_metrics, baseline_test)
    print(improvement.to_string(index=False))
    write_table(improvement, "model_vs_baseline_test")
    write_table(evaluation.confusion_frame(test_metrics).reset_index(names="actual"),
                "confusion_matrix_test")

    save_fig(viz.plot_confusion_matrix(evaluation.confusion_frame(test_metrics),
                                       f"Confusion matrix on the test split\n{best_name}"),
             "12_confusion_matrix_test")
    roc = evaluation.roc_points(best, splits.X_test, splits.y_test)
    if roc is not None:
        save_fig(viz.plot_roc(roc, test_metrics["roc_auc"],
                              f"ROC curve on the test split\n{best_name}"), "13_roc_curve_test")

    print("\n  Computing permutation importance (this takes a minute)...")
    importance = modeling.permutation_feature_importance(best, splits.X_val, splits.y_val)
    write_table(importance, "feature_importance")
    save_fig(viz.plot_feature_importance(importance), "14_feature_importance")
    print(importance.head(10).to_string(index=False))

    metrics_payload = evaluation.to_json_safe(
        {
            "selected_model": best_name,
            "decision_threshold": threshold,
            "threshold_selected_on": "validation split",
            "validation": results,
            "test": test_metrics,
            "test_baseline": baseline_test,
        }
    )
    metrics_path = resolve_path("outputs/metrics", "model_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\n  metrics -> {metrics_path.relative_to(PROJECT_ROOT)}")

    model_path, meta_path = modeling.save_pipeline(
        best, spec, metrics_payload, model_name=best_name,
        notes=(f"Selected by validation ROC-AUC from {len(results)} candidates. "
               f"Decision threshold {threshold:.3f} tuned on the validation split only."),
    )
    print(f"  model   -> {model_path.relative_to(PROJECT_ROOT)}")
    print(f"  metadata-> {meta_path.relative_to(PROJECT_ROOT)}")

    banner(f"PIPELINE COMPLETE in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
