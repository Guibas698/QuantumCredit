"""Orquestração de uma sessão Colab da Etapa 05."""
from pathlib import Path

import stage05 as experiment


def run(kind, persistent=False, upload_again=False):
    from google.colab import drive, files
    base=Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        base=Path("/content/drive/MyDrive/QuantumCredit")
    cache=base/("cache" if persistent else "data")/"fm12_v3"
    output=base/"results"/"stage05"
    output.mkdir(parents=True,exist_ok=True)
    if kind in experiment.MODELS:
        from filelock import FileLock
        cache.mkdir(parents=True,exist_ok=True)
        with FileLock(str(cache/f"stage05_{kind}.lock")):
            try:
                result=experiment.run_model(kind,cache,output)
            except KeyboardInterrupt:
                # Exportar apenas estados e métricas, sem tocar nos arquivos privados de TRAIN.
                records=[]
                for path in (cache/"stage05_checkpoints").glob("*/jobs/*.json"):
                    record=experiment.unpack(experiment.prep.read_json(path))
                    if record["spec"]["kind"]==kind:
                        records.append({"context":path.parents[1].name,**record})
                result=experiment.package(output,dict(kind=kind+"_interrupted",status="partial",
                    history=records,provenance=experiment.provenance(),
                    summary="Execução interrompida. Retome com o mesmo cache e ambiente."))
    else:
        required=list(experiment.MODELS)
        if kind=="consolidation":
            required.append("calibration")
        elif kind!="calibration":
            raise ValueError(kind)
        paths={k:output/f"QuantumCredit_05_{k}.zip" for k in required}
        missing=[k for k,p in paths.items() if upload_again or not p.exists()]
        if missing:
            print("Selecione os ZIPs de", ", ".join(missing))
            uploaded=files.upload()
            for name,content in uploaded.items():
                import io
                report=experiment.read_bundle(io.BytesIO(content))
                model=report["kind"]
                if model not in missing:
                    raise ValueError(f"ZIP inesperado: {name}")
                if report["status"]!="complete" or report["provenance"]!=experiment.provenance():
                    raise ValueError(f"Resultado incompleto ou revisão incompatível: {name}")
                dest=paths[model]
                temp=dest.with_suffix(".upload")
                temp.write_bytes(content)
                temp.replace(dest)
                missing.remove(model)
            if missing:
                raise ValueError("Faltam ZIPs de "+", ".join(missing))
        if kind=="calibration":
            result=experiment.calibrate(cache,output,paths.values())
        else:
            result=experiment.consolidate(paths.values(),output)
    report=experiment.read_bundle(result)
    print(report["summary"])
    print("Estado:",report["status"],"| Arquivo:",result)
    files.download(str(result))
    return result
