"""The Factor Table: which factor of a compound LLM system matters, from a judge and a human audit.

A study is a grid of configurations run on the same tasks, a judge's score on every output, and human ratings on
an audited random sample of the tasks. This package turns it into the Factor Table of the preprint "Which Factor
of a Compound LLM System Matters? Deployment-Side Evals with a Judge and a Human Audit"
(https://zenodo.org/records/24869690): one line per main effect and interaction, with the corrected effect, what
the judge alone would say, the judge's bias, shares, and tests. It also holds the planning formulas: the audit
needed for a power, and the split of a budget between judged and audited tasks.

Quick start::

    import factor_table as ft

    grid = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short"))))
    study = ft.Study.from_long(runs, grid)    # one line per task and configuration
    result = ft.fit(study, "judge")
    ft.joint_tests(result)                    # step 1: do the configurations differ at all?
    ft.format_table(ft.factor_table(result))  # step 2: the table, as the paper prints it

Where things live, and where they are in the paper:

==================  ==========================================  ====================
Module              Contents                                    Paper
==================  ==========================================  ====================
``design``          Factor, Grid, contrasts                     Sections 3.1, 3.2
``study``           Study, Study.from_long, sample_audit        Section 3.1
``estimation``      fit, Estimate, Fit                          Sections 4.1 to 4.4
``inference``       multiplier, f_test                          Section 4.5
``tables``          factor_table, joint_tests, category_table   Sections 4.3 to 4.5
``comparisons``     planned, comparison, pairwise               Sections 4.5, 4.6
``planning``        plan_inputs, variance, power, audit_size,   Section 5
                    budget, cost_factor, pilot_margin
``report``          format_table
``errors``          the errors and warnings raised
==================  ==========================================  ====================
"""

from __future__ import annotations

from .comparisons import comparison, pairwise, planned
from .design import Factor, Grid, contrasts
from .errors import (
    AuditMaskError,
    CategoryError,
    DegenerateVarianceWarning,
    FactorTableError,
    GridError,
    NonFiniteScoreError,
    PlanningInputError,
    ShapeError,
    StudyDataError,
    TaskIdError,
    UnknownNameError,
)
from .estimation import Estimate, Fit, fit
from .inference import f_test, multiplier
from .planning import (
    audit_size,
    bias_variance,
    budget,
    cost_factor,
    pilot_margin,
    plan_inputs,
    power,
    power_joint,
    variance,
)
from .report import format_table
from .study import Study, sample_audit
from .tables import COLUMNS, FACTOR_TABLE_COLUMNS, category_table, factor_table, joint_tests

__version__ = "0.4.0"

__all__ = [
    "COLUMNS",
    "FACTOR_TABLE_COLUMNS",
    "AuditMaskError",
    "CategoryError",
    "DegenerateVarianceWarning",
    "Estimate",
    "Factor",
    "FactorTableError",
    "Fit",
    "Grid",
    "GridError",
    "NonFiniteScoreError",
    "PlanningInputError",
    "ShapeError",
    "Study",
    "StudyDataError",
    "TaskIdError",
    "UnknownNameError",
    "__version__",
    "audit_size",
    "bias_variance",
    "budget",
    "category_table",
    "comparison",
    "contrasts",
    "cost_factor",
    "f_test",
    "factor_table",
    "fit",
    "format_table",
    "joint_tests",
    "multiplier",
    "pairwise",
    "pilot_margin",
    "plan_inputs",
    "planned",
    "power",
    "power_joint",
    "sample_audit",
    "variance",
]
