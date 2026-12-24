"""Hygiene and structural validation tests for Colab Ultra notebooks and README."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
NB_01 = NOTEBOOKS_DIR / "01_preflight_and_train.ipynb"
NB_02 = NOTEBOOKS_DIR / "02_calibrate_eval_publish.ipynb"
README_PATH = REPO_ROOT / "README.md"

SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"ghp_[A-Za-z0-9]{10,}"),
    re.compile(r"github_pat_"),
)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def _strip_ipython_magics(source: str) -> str:
    """Strip IPython shell/magic lines so code cells can be checked with ``ast.parse``."""
    stripped_lines = source.lstrip().splitlines()
    if stripped_lines and stripped_lines[0].startswith("%%"):
        return ""

    out: list[str] = []
    for line in source.splitlines():
        ltrimmed = line.lstrip()
        if ltrimmed.startswith(("!", "%")):
            indent = line[: len(line) - len(ltrimmed)]
            out.append(f"{indent}pass")
        else:
            out.append(line)
    return "\n".join(out)


def _load_notebook(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw)


def _assert_no_secrets(text: str, label: str) -> None:
    for pattern in SECRET_PATTERNS:
        match = pattern.search(text)
        assert match is None, f"Potential secret matching {pattern.pattern!r} found in {label}"


def test_notebooks_valid_json_syntax_and_no_secrets() -> None:
    """Validate nbformat >= 4, Python syntax, no secrets, and preflight ordering."""
    for nb_path in (NB_01, NB_02):
        raw = nb_path.read_text(encoding="utf-8")
        _assert_no_secrets(raw, str(nb_path.name))
        nb = json.loads(raw)
        assert nb.get("nbformat", 0) >= 4, f"{nb_path.name} must have nbformat >= 4"
        cells = nb.get("cells")
        assert isinstance(cells, list) and len(cells) > 0, f"{nb_path.name} has no cells"

        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert len(code_cells) > 0, f"{nb_path.name} has no code cells"
        for idx, cell in enumerate(code_cells):
            cleaned = _strip_ipython_magics(_cell_source(cell))
            if not cleaned.strip():
                continue
            try:
                ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}")
            except SyntaxError as exc:
                raise AssertionError(
                    f"SyntaxError in {nb_path.name} code cell {idx}: {exc}"
                ) from exc

    nb1_text = "\n".join(_cell_source(c) for c in _load_notebook(NB_01)["cells"])
    assert "https://github.com/kunal0011/omni-decision.git" in nb1_text
    assert "@github.com" not in nb1_text

    check_pos = nb1_text.find("omni-decision-check-data --live")
    train_pos = nb1_text.find("omni-decision-train")
    assert check_pos != -1, (
        "01_preflight_and_train.ipynb must call omni-decision-check-data --live"
    )
    assert train_pos != -1, "01_preflight_and_train.ipynb must call omni-decision-train"
    assert check_pos < train_pos, (
        "omni-decision-check-data --live must run before omni-decision-train"
    )


def test_notebook_01_preflight_and_training_contract() -> None:
    """Ensure Notebook 01 covers GPU check, key assertion, smoke CU gate, and Stage 1->2."""
    nb1 = _load_notebook(NB_01)
    text = "\n".join(_cell_source(c) for c in nb1["cells"])

    assert "from_pretrained_backbone" in text
    assert "answerdotai/ModernBERT-large" in text
    assert "250" in text
    assert "stage1_a100.yaml" in text
    assert "stage2_a100.yaml" in text
    assert "--resume auto" in text
    assert "--init-from" in text
    assert "--smoke" in text
    assert "drive.mount" in text


def test_notebook_02_calibrate_eval_export_publish_contract() -> None:
    """Ensure Notebook 02 covers onnxconverter-common, cal/eval, parity, and safe HF publish."""
    nb2 = _load_notebook(NB_02)
    text = "\n".join(_cell_source(c) for c in nb2["cells"])

    assert "onnxconverter-common" in text
    assert "calibration.json" in text
    assert "massive_zs" in text
    assert "arc_challenge_zs" in text
    assert "clinc_oos_abstention" in text
    assert "verify_onnx_parity" in text
    assert "LayerNorm" in text
    assert "Softmax" in text
    assert 'userdata.get("HF_TOKEN")' in text or "userdata.get('HF_TOKEN')" in text
    assert "kunal0011/omni-decision-v1" in text
    assert "publish_to_hf_hub" in text
    assert "make_public_if_passed" in text


def test_readme_no_secrets_and_key_sections() -> None:
    """Ensure README documents architecture, gates, quickstarts, Colab links, and license."""
    text = README_PATH.read_text(encoding="utf-8")
    _assert_no_secrets(text, "README.md")

    assert "kunal0011/omni-decision-v1" in text
    assert "https://github.com/kunal0011/omni-decision.git" in text
    assert "Apache-2.0" in text or "Apache 2.0" in text
    assert "trust_remote_code=True" in text
    assert "OnnxDecisionEngine" in text
    assert "omni-decision-serve" in text
    assert "Dockerfile" in text or "docker" in text.lower()
    assert "01_preflight_and_train.ipynb" in text
    assert "02_calibrate_eval_publish.ipynb" in text
    assert "overall_macro_accuracy" in text or "0.80" in text
