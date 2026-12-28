"""The example and the simulation script run to the end, without network access."""

from __future__ import annotations

import contextlib
import io
import runpy
import warnings
from pathlib import Path

import factor_table as ft

ROOT = Path(__file__).parents[1]


def test_public_api_is_complete() -> None:
    for name in ft.__all__:
        assert hasattr(ft, name), name
    names_of_0_3_0 = [
        "Factor",
        "Grid",
        "Study",
        "contrasts",
        "Estimate",
        "Fit",
        "fit",
        "multiplier",
        "f_test",
        "factor_table",
        "joint_tests",
        "category_table",
        "format_table",
        "planned",
        "comparison",
        "pairwise",
        "plan_inputs",
        "variance",
        "bias_variance",
        "power",
        "power_joint",
        "audit_size",
        "budget",
        "cost_factor",
        "pilot_margin",
    ]
    assert set(names_of_0_3_0) <= set(ft.__all__)


def test_quickstart_example_runs() -> None:
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(str(ROOT / "examples" / "quickstart.py"), run_name="__main__")
    assert "Effect, corrected (band)" in printed.getvalue()


def test_simulation_checks_run_at_a_small_scale() -> None:
    """Every check of Appendix B runs. Its verdicts are only meaningful at full scale, so they are not asserted."""
    module = runpy.run_path(str(ROOT / "scripts" / "sim_checks.py"), run_name="sim_checks")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for check in module["CHECKS"]:
            check(0.005)
    assert printed.getvalue().count("\n") > 100
