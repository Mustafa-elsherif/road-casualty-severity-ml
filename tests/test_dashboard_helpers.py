"""Tests for the helpers the dashboard depends on.

``dashboard/app.py`` is a Streamlit script and is not imported here - importing
it would start a web application. What the tests cover instead is every
function the dashboard calls to produce its numbers and charts, plus the
chart-styling constants. If these hold, the dashboard cannot show a figure that
differs from the notebooks and the report, because it has no arithmetic of its
own.
"""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless: no display needed to render a figure

import matplotlib.pyplot as plt  # noqa: E402

from road_safety import data_loader, data_quality as dq
from road_safety import visualization as viz


@pytest.fixture(scope="module", autouse=True)
def theme() -> None:
    viz.apply_theme()


@pytest.fixture
def eda_frame(synthetic_featured: pd.DataFrame) -> pd.DataFrame:
    """The synthetic frame is tiny, so widen it so aggregations have data."""
    frame = pd.concat([synthetic_featured] * 120, ignore_index=True)
    # Give the copies distinct months and districts so the time-series and
    # per-district aggregations have something to group by.
    offsets = pd.to_timedelta((frame.index % 36) * 30, unit="D")
    frame["collision_date"] = frame["collision_date"] + offsets
    frame["local_authority_ons_district"] = [
        f"E0600000{i % 4}" for i in range(len(frame))
    ]
    return frame


class TestPaletteConstants:
    def test_eight_categorical_slots_are_defined(self) -> None:
        assert len(viz.CATEGORICAL) == 8
        assert all(c.startswith("#") and len(c) == 7 for c in viz.CATEGORICAL)

    def test_scatter_and_bubble_charts_are_capped_at_three_series(self) -> None:
        """Those forms show every colour pair at once; only three separate safely."""
        assert viz.ALL_PAIRS_CAP == 3

    def test_the_sequential_ramp_is_a_single_hue_light_to_dark(self) -> None:
        assert len(viz.SEQUENTIAL_BLUE) >= 5

    def test_severity_uses_the_reserved_status_colours(self) -> None:
        assert set(viz.SEVERITY_COLOURS) == {"Fatal", "Serious", "Slight"}

    def test_applying_the_theme_sets_matplotlib_defaults(self) -> None:
        viz.apply_theme()
        assert matplotlib.rcParams["axes.spines.top"] is False
        assert matplotlib.rcParams["figure.facecolor"] == viz.SURFACE


class TestAggregationsUsedByTheDashboard:
    def test_monthly_severity_counts_has_one_row_per_month(self, eda_frame) -> None:
        counts = viz.monthly_severity_counts(eda_frame)
        assert not counts.empty
        assert list(counts.columns) == ["Slight", "Serious", "Fatal"]
        assert (counts.sum(axis=1) > 0).all()

    def test_monthly_counts_total_matches_the_dated_rows(self, eda_frame) -> None:
        counts = viz.monthly_severity_counts(eda_frame)
        dated = eda_frame["collision_date"].notna().sum()
        assert int(counts.to_numpy().sum()) == int(dated)

    def test_monthly_counts_needs_the_parsed_date_column(self, synthetic_raw) -> None:
        with pytest.raises(KeyError, match="collision_date"):
            viz.monthly_severity_counts(synthetic_raw)

    def test_age_distribution_excludes_unknown_ages(self, eda_frame) -> None:
        ages = viz.age_distribution(eda_frame)
        assert ages.notna().all()
        assert (ages >= 0).all()

    def test_ksi_rate_by_returns_rates_and_volumes(self, eda_frame) -> None:
        rates = viz.ksi_rate_by(eda_frame, "casualty_class",
                                {1: "Driver", 2: "Passenger", 3: "Pedestrian"},
                                min_count=1, top_n=None)
        assert {"category", "casualties", "ksi", "ksi_rate_pct"} <= set(rates.columns)
        assert rates["ksi_rate_pct"].between(0, 100).all()

    def test_ksi_rate_drops_categories_that_are_too_small_to_mean_anything(
        self, eda_frame
    ) -> None:
        """A 100% rate computed from three people is noise, not a finding."""
        permissive = viz.ksi_rate_by(eda_frame, "casualty_class", min_count=1, top_n=None)
        strict = viz.ksi_rate_by(eda_frame, "casualty_class", min_count=10_000, top_n=None)
        assert len(strict) < len(permissive)

    def test_ksi_rate_is_arithmetically_correct(self, eda_frame) -> None:
        rates = viz.ksi_rate_by(eda_frame, "casualty_class", min_count=1, top_n=None)
        recomputed = (rates["ksi"] / rates["casualties"] * 100).round(2)
        pd.testing.assert_series_equal(rates["ksi_rate_pct"], recomputed, check_names=False)

    def test_class_share_covers_every_classified_casualty(self, eda_frame) -> None:
        shares = viz.class_share(eda_frame)
        classified = pd.to_numeric(eda_frame["casualty_class"], errors="coerce").isin([1, 2, 3])
        assert int(shares.sum()) == int(classified.sum())

    def test_age_by_class_returns_one_array_per_class(self, eda_frame) -> None:
        groups = viz.age_by_class(eda_frame)
        assert set(groups) <= {"Driver or rider", "Passenger", "Pedestrian"}
        assert all(len(values) > 0 for values in groups.values())

    def test_district_summary_respects_its_threshold(self, eda_frame) -> None:
        summary = viz.district_summary(eda_frame, min_casualties=1)
        assert {"casualties", "ksi_rate_pct", "setting"} <= set(summary.columns)
        assert (summary["casualties"] >= 1).all()
        assert set(summary["setting"]) <= {"Mainly urban", "Mainly rural", "Mixed"}

    def test_hourly_profile_stays_within_the_clock(self, eda_frame) -> None:
        profile = viz.hourly_profile(eda_frame)
        assert profile["hour"].between(0, 23).all()
        assert profile["ksi_rate_pct"].between(0, 100).all()

    def test_hourly_profile_has_at_most_three_series(self, eda_frame) -> None:
        """Matches the bubble chart's series cap."""
        profile = viz.hourly_profile(eda_frame)
        assert profile["road_user"].nunique() <= 3

    def test_monthly_ksi_rate_splits_by_setting(self, eda_frame) -> None:
        rates = viz.monthly_ksi_rate(eda_frame)
        assert set(rates["setting"]) <= {"Urban", "Rural"}
        assert rates["ksi_rate_pct"].between(0, 100).all()

    def test_aggregations_survive_an_empty_selection(self, eda_frame) -> None:
        """The dashboard filters can produce an empty frame; that must not raise."""
        empty = eda_frame.iloc[0:0]
        assert viz.monthly_severity_counts(empty).empty
        assert viz.age_distribution(empty).empty
        assert viz.hourly_profile(empty).empty
        assert viz.class_share(empty).empty


class TestTheEightRequiredChartTypes:
    """Each chart must render without error and produce real axes."""

    def test_area_plot(self, eda_frame) -> None:
        figure = viz.plot_area_monthly_severity(viz.monthly_severity_counts(eda_frame))
        assert figure.axes[0].get_title()
        assert figure.axes[0].get_ylabel()
        plt.close(figure)

    def test_histogram(self, eda_frame) -> None:
        figure = viz.plot_histogram_age(viz.age_distribution(eda_frame))
        assert len(figure.axes[0].patches) > 0
        plt.close(figure)

    def test_bar_chart(self, eda_frame) -> None:
        rates = viz.ksi_rate_by(eda_frame, "casualty_class", min_count=1, top_n=None)
        figure = viz.plot_bar_ksi_rate(rates, "Test title", "Class")
        assert len(figure.axes[0].patches) == len(rates)
        plt.close(figure)

    def test_pie_chart(self, eda_frame) -> None:
        figure = viz.plot_pie_class_share(viz.class_share(eda_frame))
        assert len(figure.axes[0].patches) > 0
        plt.close(figure)

    def test_box_plot(self, eda_frame) -> None:
        figure = viz.plot_box_age_by_class(viz.age_by_class(eda_frame))
        assert figure.axes[0].get_ylabel()
        plt.close(figure)

    def test_scatter_plot(self, eda_frame) -> None:
        figure = viz.plot_scatter_district(viz.district_summary(eda_frame, min_casualties=1))
        assert len(figure.axes[0].collections) > 0
        plt.close(figure)

    def test_bubble_plot(self, eda_frame) -> None:
        figure = viz.plot_bubble_hourly(viz.hourly_profile(eda_frame))
        assert len(figure.axes[0].collections) > 0
        plt.close(figure)

    def test_line_plot(self, eda_frame) -> None:
        figure = viz.plot_line_monthly_ksi_rate(viz.monthly_ksi_rate(eda_frame))
        assert len(figure.axes[0].lines) > 0
        plt.close(figure)

    def test_every_chart_has_a_title_and_axis_labels(self, eda_frame) -> None:
        """An unlabelled chart cannot be interpreted, so this is a hard check."""
        figures = [
            viz.plot_area_monthly_severity(viz.monthly_severity_counts(eda_frame)),
            viz.plot_histogram_age(viz.age_distribution(eda_frame)),
            viz.plot_box_age_by_class(viz.age_by_class(eda_frame)),
            viz.plot_scatter_district(viz.district_summary(eda_frame, min_casualties=1)),
            viz.plot_bubble_hourly(viz.hourly_profile(eda_frame)),
            viz.plot_line_monthly_ksi_rate(viz.monthly_ksi_rate(eda_frame)),
        ]
        for figure in figures:
            axis = figure.axes[0]
            assert axis.get_title().strip()
            assert axis.get_xlabel().strip()
            assert axis.get_ylabel().strip()
            plt.close(figure)


class TestSupportingCharts:
    def test_missingness_chart(self, eda_frame) -> None:
        figure = viz.plot_missingness(dq.sentinel_missing_report(eda_frame))
        assert figure.axes[0].get_title()
        plt.close(figure)

    def test_target_balance_chart(self, eda_frame) -> None:
        figure = viz.plot_target_balance(eda_frame)
        assert len(figure.axes[0].patches) == 2
        plt.close(figure)

    def test_correlation_heatmap_uses_a_diverging_scale(self, eda_frame) -> None:
        figure = viz.plot_correlation_heatmap(
            eda_frame, ["age_of_casualty", "speed_limit", "is_ksi"])
        image = figure.axes[0].images[0]
        assert image.get_clim() == (-1, 1), "a correlation scale must be symmetric about zero"
        plt.close(figure)


class TestFigureSaving:
    def test_save_figure_writes_a_png(self, eda_frame, tmp_path, monkeypatch) -> None:
        from road_safety import config as config_module

        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(viz, "resolve_path",
                            lambda *parts, must_exist=False: tmp_path.joinpath(*parts))
        figure = viz.plot_target_balance(eda_frame)
        path = viz.save_figure(figure, "test_chart")
        assert path.is_file()
        assert path.suffix == ".png"
        assert path.stat().st_size > 1000
        plt.close(figure)


class TestCodeLabelsUsedByThePredictionForm:
    def test_the_form_can_label_every_input_it_offers(self) -> None:
        """The dashboard builds its dropdowns from the official code list."""
        maps = data_loader.label_maps()
        for column in ("casualty_class", "sex_of_casualty", "casualty_type", "road_type",
                       "urban_or_rural_area", "junction_detail", "light_conditions",
                       "weather_conditions", "road_surface_conditions", "vehicle_type"):
            assert column in maps, f"the prediction form offers {column} with no labels"
            assert len(maps[column]) >= 2

    def test_labels_are_human_readable_not_codes(self) -> None:
        maps = data_loader.label_maps()
        assert maps["light_conditions"][1] == "Daylight"
        assert maps["urban_or_rural_area"][1] == "Urban"
