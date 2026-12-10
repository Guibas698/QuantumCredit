"""Demonstração embutida no Colab; somente dados agregados e uma entrada hipotética."""
import json
import sys

from config import CORE
from services import inference
from services.results import table

def main():
    from stage03 import numpy_qfm_noncommuting
    import numpy as np

    params=json.load(sys.stdin)
    width=params["qubits"]
    angles=np.asarray(params["angles"],dtype=float).reshape(1,width)
    obs,_=numpy_qfm_noncommuting(angles,width,entangle=params["entangle"])
    f1=table("inferencia_confirmatoria_F1")
    result={"observaveis":obs[0].tolist(),"contrastes":f1[["contraste","metrica","estimativa_orientada","categoria_conjunta"]].to_dict("records")}
    if inference.prerequisites():
        try:
            values=inference.example()
            values.update(params.get("contrato",{}))
            result["estimativas"]=inference.estimate(values,params["part"],params["quarter"],CORE).to_dict("records")
        except (OSError,KeyError,ValueError,ImportError) as exc:
            result["modo_publico"]=str(exc)
    else:
        result["modo_publico"]="Cache de TRAIN ou pacote privado 08.01 ausente."
    print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
