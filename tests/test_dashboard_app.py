"""Functional tests that actually run the Streamlit application.

These use `streamlit.testing.v1.AppTest`, which executes `dashboard/app.py` in
process - the real script, with the real data and the real model - and exposes
the resulting widgets and elements. That is stronger evidence than importing a
helper: it proves each page renders without raising.

The suite skips cleanly when the pipeline has not been run, so it is still
useful on a fresh checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from road_safety.config import cfg_path, resolve_path  # noqa: E402

APP = PROJECT_ROOT / "dashboard" / "app.py"

# Running the app loads a 389,132-row dataset and fits nothing, but it still
# takes a few seconds per page, so the timeout is generous.
TIMEOUT = 180

PAGES = [
    "A. Project overview",
    "B. Dataset explorer",
    "C. Data quality analysis",
    "D. Interactive EDA",
    "E. Before / after cleaning",
    "F. Processing & export",
    "G. Severity prediction",
]


def require_pipeline() -> None:
    if not resolve_path("data/processed/analysis_clean.parquet").is_file():
        pytest.skip("Cleaned dataset not found; run `python scripts/run_pipeline.py` first.")


@pytest.fixture(scope="module")
def app_test():
    from streamlit.testing.v1 import AppTest

    require_pipeline()
    return AppTest.from_file(str(APP), default_timeout=TIMEOUT)


class TestApplicationRuns:
    def test_the_app_starts_without_raising(self, app_test) -> None:
        app = app_test.run()
        assert not app.exception, f"Dashboard raised: {app.exception}"

    def test_the_sidebar_offers_every_page(self, app_test) -> None:
        app = app_test.run()
        options = app.sidebar.radio[0].options
        assert options == PAGES

    def test_the_sidebar_exposes_filters(self, app_test) -> None:
        app = app_test.run()
        # Year, area setting, road-user class and severity are multiselects;
        # age is a slider; "keep unknown age" is a checkbox.
        assert len(app.sidebar.multiselect) >= 4
        assert len(app.sidebar.slider) >= 1
        assert len(app.sidebar.checkbox) >= 1


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page: str) -> None:
    """Each of the seven pages must run end to end without an exception."""
    from streamlit.testing.v1 import AppTest

    require_pipeline()
    app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, f"Page '{page}' raised: {app.exception}"
    # A page that rendered nothing is a failure even without an exception.
    assert len(app.markdown) + len(app.dataframe) + len(app.header) > 0


class TestFiltersDoNotBreakPages:
    def test_an_empty_filter_selection_shows_a_warning_not_a_crash(self) -> None:
        """Deselecting every severity leaves no rows; the app must cope."""
        from streamlit.testing.v1 import AppTest

        require_pipeline()
        app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        app.sidebar.radio[0].set_value("D. Interactive EDA").run()

        severity = next(m for m in app.sidebar.multiselect
                        if "severity" in m.label.lower())
        severity.set_value([]).run()

        assert not app.exception, f"An empty selection raised: {app.exception}"

    def test_narrowing_to_one_year_still_renders(self) -> None:
        from streamlit.testing.v1 import AppTest

        require_pipeline()
        app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        app.sidebar.radio[0].set_value("D. Interactive EDA").run()

        year = next(m for m in app.sidebar.multiselect if "year" in m.label.lower())
        year.set_value([year.options[0]]).run()

        assert not app.exception, f"Filtering to one year raised: {app.exception}"


class TestPredictionPage:
    @pytest.fixture(autouse=True)
    def require_model(self) -> None:
        if not cfg_path("model_pipeline").is_file():
            pytest.skip("No saved model; run `python scripts/run_pipeline.py` first.")

    def test_the_prediction_form_is_present(self) -> None:
        from streamlit.testing.v1 import AppTest

        require_pipeline()
        app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        app.sidebar.radio[0].set_value("G. Severity prediction").run()

        assert not app.exception, f"Prediction page raised: {app.exception}"
        assert len(app.number_input) >= 1, "no numeric inputs on the prediction form"
        assert len(app.selectbox) >= 5, "no categorical inputs on the prediction form"
        assert len(app.button) >= 1, "no submit button"

    def test_submitting_the_form_produces_a_real_prediction(self) -> None:
        """The headline claim of the dashboard, exercised end to end."""
        from streamlit.testing.v1 import AppTest

        require_pipeline()
        app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        app.sidebar.radio[0].set_value("G. Severity prediction").run()

        app.button[0].click().run()
        assert not app.exception, f"Submitting the form raised: {app.exception}"

        # A prediction renders either a success or an error callout naming the
        # predicted class, so one of the two must now be present.
        rendered = " ".join(block.value for block in app.markdown) \
            + " ".join(block.value for block in app.success) \
            + " ".join(block.value for block in app.error)
        assert "Predicted" in rendered, "no prediction was displayed"

    def test_the_page_shows_honest_metrics_and_limitations(self) -> None:
        from streamlit.testing.v1 import AppTest

        require_pipeline()
        app = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        app.sidebar.radio[0].set_value("G. Severity prediction").run()

        rendered = " ".join(block.value for block in app.markdown)
        assert "threshold" in rendered.lower(), "the tuned threshold is not disclosed"
