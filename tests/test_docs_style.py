"""The public copy follows the house rules: American English, no em dashes, no semicolons in prose, the paper
described as a preprint and linked to its record, the methods it builds on credited, no email addresses."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PROSE = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "CITATION.cff"]

BRITISH = re.compile(r"\b(centre[sd]?|colour\w*|behaviour\w*|favour\w*|analys(e|ed|ing)|modelling|labelled|"
                     r"licence|optimis\w*|organis\w*|normalis\w*|standardis\w*|summaris\w*|minimis\w*|maximis\w*|"
                     r"recognis\w*|catalogue|whilst|programme)\b", re.IGNORECASE)
VENUES = re.compile(r"\b(TMLR|Transactions on Machine Learning Research|NeurIPS|ICML|ICLR|JMLR|AISTATS|"
                    r"Journal of Machine Learning Research)\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _docstrings() -> list[tuple[str, str]]:
    found = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                text = ast.get_docstring(node)
                if text:
                    found.append((f"{path.name}:{getattr(node, 'name', 'module')}", text))
    return found


def _prose(text: str) -> str:
    """The text without code blocks and inline code."""
    return re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.DOTALL))


@pytest.mark.parametrize("path", PROSE, ids=lambda p: p.name)
def test_public_copy(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "—" not in text, "no em dashes"
    if path.name == "README.md":
        assert ";" not in text, "no semicolons anywhere in the README, code output included"
    else:
        assert ";" not in _prose(text), "no semicolons in prose"
    assert not BRITISH.search(text), f"British spelling: {BRITISH.search(text)}"
    assert not VENUES.search(text), "do not name a journal or a venue"


def test_readme_describes_and_credits_the_paper() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "preprint (not peer reviewed)" in text
    assert "https://zenodo.org/records/24869690" in text
    for credit in ("Prediction-Powered Inference", "Angelopoulos et al., 2023", "Cochran", "1977", "factorial ANOVA"):
        assert credit in text, credit


def test_docstrings() -> None:
    for where, text in _docstrings():
        assert "—" not in text, f"em dash in {where}"
        assert ";" not in _prose(text), f"semicolon in the prose of {where}"
        assert not BRITISH.search(text), f"British spelling in {where}: {BRITISH.search(text)}"


def test_no_email_address_in_the_repository() -> None:
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    for name in files:
        path = ROOT / name
        if path.suffix in {".json", ".png", ".pdf"} or not path.is_file():
            continue
        match = EMAIL.search(path.read_text(encoding="utf-8", errors="ignore"))
        assert match is None, f"{name} holds an email address: {match.group(0) if match else ''}"
