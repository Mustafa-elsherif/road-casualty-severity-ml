"""
road_safety
===========

Reusable data-cleansing and preprocessing library for the CET341 project on
UK road casualty severity (DfT STATS19 open data).

Every notebook, script, test and the Streamlit dashboard import their logic
from this package, so there is exactly one implementation of each step.
"""

__version__ = "1.0.0"

from .config import PROJECT_ROOT, get_config, resolve_path  # noqa: F401
