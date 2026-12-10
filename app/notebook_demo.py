"""Demonstração programática compatível com notebooks/09_01_prototype_demo.ipynb (registro histórico)."""
from __future__ import annotations

import json
import sys

import numpy as np

from config import CORE, SYNTHETIC_PRESETS
from services import inference
from services.quantum_sim import simulate_qfm_noncommuting
from services.results import table


def main() -> None:
    params = json.load(sys.stdin)
    width = int(params["qubits"])
    angles = np.asarray(params["angles"], dtype=float).reshape(1, width)
    obs, _ = simulate_qfm_noncommuting(angles, width, entangle=bool(params["entangle"]))
    f1 = table("inferencia_confirmatoria_F1")
    result: dict[str, object] = {
        "observaveis": obs[0].tolist(),
        "contrastes": f1[["contraste", "metrica", "estimativa_orientada", "categoria_conjunta"]].to_dict("records"),
    }
    status = inference.runtime_status()
    if status.get("ready"):
        try:
            first_preset = next(iter(SYNTHETIC_PRESETS.values()))
            values = dict(first_preset["values"])  # type: ignore[arg-type]
            values.update(params.get("contrato", {}))
            sim = inference.simulate_contract(values, str(params["part"]), str(params["quarter"]), [])
            preds = sim["predictions"]
            result["estimativas"] = preds[preds["code"].isin(CORE)].to_dict("records")
        except (OSError, KeyError, ValueError, ImportError) as exc:
            result["modo_publico"] = str(exc)
    else:
        result["modo_publico"] = str(status.get("detail", "Pacote privado 08.01 ausente."))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
