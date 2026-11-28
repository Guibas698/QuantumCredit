"""Validação estrutural dos 5 notebooks da Etapa 02 (sem execução pesada local)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_NOTEBOOKS = [
    "02_01_dataset_acquisition.ipynb",
    "02_02_dataset_audit.ipynb",
    "02_03_temporal_audit.ipynb",
    "02_04_classical_pilot.ipynb",
    "02_05_quantum_feasibility.ipynb",
]


@pytest.mark.parametrize("nb_name", EXPECTED_NOTEBOOKS)
def test_notebook_schema_syntax_portability_and_hash(nb_name: str) -> None:
    nb_path = REPO_ROOT / "notebooks" / nb_name
    assert nb_path.exists(), f"Notebook ausente: {nb_path}"

    raw_text = nb_path.read_text(encoding="utf-8")
    # Proibição de caminhos locais absolutos e credenciais
    lowered = raw_text.lower()
    assert "c:\\users" not in lowered and "c:/users" not in lowered
    assert "onedrive" not in lowered
    assert "api_key=" not in lowered and "password=" not in lowered

    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    stage02_sha = hashlib.sha256((REPO_ROOT / "src" / "stage02.py").read_bytes()).hexdigest()
    assert stage02_sha in raw_text, f"SHA-256 atualizado de src/stage02.py não encontrado em {nb_name}"

    code_concat = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            # Não fingir outputs executados localmente
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse(src, filename=f"{nb_name}:{cell['id']}")
            code_concat.append(src)

    joined_code = "\n".join(code_concat)
    assert "pip" in joined_code
    assert "set_global_seeds" in joined_code
    assert "execute_task" in joined_code
    assert "files.download" in joined_code
