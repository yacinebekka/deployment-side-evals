"""The README runs as written, and prints what it says it prints.

Every ``python`` block of the README is executed in order, in one namespace. When a ``text`` block follows a
``python`` block directly, it must match what that block printed.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).parents[1] / "README.md"
BLOCK = re.compile(r"```(\w*)\n(.*?)```", re.DOTALL)


def _blocks() -> list[tuple[str, str]]:
    return [(language, body) for language, body in BLOCK.findall(README.read_text(encoding="utf-8"))]


def _clean(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


@pytest.mark.filterwarnings("ignore::factor_table.DegenerateVarianceWarning")
def test_readme_examples_print_what_the_readme_shows() -> None:
    namespace: dict[str, object] = {"__name__": "readme"}
    blocks = _blocks()
    checked = 0
    for i, (language, body) in enumerate(blocks):
        if language != "python":
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(body, f"README block {i}", "exec"), namespace)  # noqa: S102
        if i + 1 < len(blocks) and blocks[i + 1][0] == "text":
            assert _clean(printed.getvalue()) == _clean(blocks[i + 1][1]), f"README block {i} prints something else"
            checked += 1
    assert checked >= 3, "the README should show the output of its examples"
