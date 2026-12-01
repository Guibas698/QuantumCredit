"""Recuperação de TRAIN para o Colab sem alterar a aquisição congelada."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZipFile
import shutil

import pandas as pd
import requests
from filelock import FileLock

from stage07 import base, prep


class CoreTrainData(base.TrainData):
    """Usa a projeção auditada quando o SAS não está disponível."""
    def __init__(self, path):
        prep.verify_freeze()
        core = pd.read_parquet(path)
        x, y = prep.coerce_partition(core, "TRAIN")
        self.q = x.pop("quarter")
        self.raw, self.y = x, y["dflag"]
        self.dev = x.index[self.q.isin(prep.CONFIG["development"])]
        q4 = x.index[self.q.eq("2016Q4")]
        bucket = base.buckets(q4)
        sel, cal, _ = base.CFG["q4_percent"]
        self.parts = {"selection": q4[bucket < sel],
                      "calibration": q4[(bucket >= sel) & (bucket < sel+cal)],
                      "assessment": q4[bucket >= sel+cal]}
        self.split_hashes = {k:prep.membership(v) for k,v in {"dev":self.dev, **self.parts}.items()}


def restore(cache, directories):
    record = prep.data.SPEC["TRAIN"]
    audit = prep.AUDIT["TRAIN"]
    for directory in dict.fromkeys([cache, *map(Path, directories)]):
        for path in (directory/"parquet/TRAIN_core.parquet", directory/"TRAIN_core.parquet"):
            if path.is_file() and prep.data.sha256_file(path)==audit["parquet_core"]["parquet_sha256"]:
                print("Usando Parquet de TRAIN conferido pelo SHA-256.", flush=True)
                target = cache/"parquet/TRAIN_core.parquet"
                if path!=target:
                    target.parent.mkdir(parents=True,exist_ok=True)
                    pending = target.with_suffix(".restore")
                    shutil.copyfile(path,pending)
                    if prep.data.sha256_file(pending)!=audit["parquet_core"]["parquet_sha256"]:
                        raise ValueError("Falha ao copiar o Parquet de TRAIN")
                    pending.replace(target)
                return CoreTrainData(target)
        sas = directory/"TRAIN.sas7bdat"
        archive = directory/record["arquivo"]
        if not sas.is_file() and not archive.is_file():
            continue
        if sas.is_file() and prep.data.sha256_file(sas)==audit["sas"]["sha256_membro_extraido"]:
            if sas != cache/"TRAIN.sas7bdat":
                shutil.copyfile(sas, cache/"TRAIN.restore")
                (cache/"TRAIN.restore").replace(cache/"TRAIN.sas7bdat")
        elif archive.is_file():
            with ZipFile(archive) as z:
                member = z.getinfo(record["membro"])
                if member.file_size!=record["bytes"] or member.CRC!=record["crc"]:
                    raise ValueError("Membro TRAIN incompatível no ZIP local")
                with z.open(member) as src, NamedTemporaryFile(dir=cache,delete=False) as tmp:
                    pending = Path(tmp.name)
                    shutil.copyfileobj(src,tmp)
            try:
                if prep.data.sha256_file(pending)!=audit["sas"]["sha256_membro_extraido"]:
                    raise ValueError("SHA-256 de TRAIN divergente")
                pending.replace(cache/"TRAIN.sas7bdat")
            finally:
                pending.unlink(missing_ok=True)
        else:
            continue
        meta = cache/"TRAIN.json"
        try:
            previous = prep.read_json(meta)
        except (FileNotFoundError, ValueError):
            previous = {}
        if (previous.get("sha256_membro_extraido")!=audit["sas"]["sha256_membro_extraido"]
                or previous.get("origem")!=record):
            prep.save_json(meta,{"particao":"TRAIN","origem":record,
                                 "sha256_membro_extraido":audit["sas"]["sha256_membro_extraido"],
                                 "cache_reutilizado":True})
        print("Usando SAS de TRAIN conferido pelo SHA-256.", flush=True)
        break
    return None


def load_train(cache, directories, wait=sleep):
    cache.mkdir(exist_ok=True,parents=True)
    with FileLock(str(cache/"stage05_train_prepare.lock")):
        restored = restore(cache,directories)
    if restored is not None:
        return restored
    for attempt in range(4):
        try:
            return base.TrainData(cache)
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as exc:
            if isinstance(exc,requests.HTTPError) and (exc.response is None or
                    exc.response.status_code not in (408,429,500,502,503,504)):
                raise
            if attempt==3:
                raise RuntimeError("Fonte de TRAIN indisponível após 4 tentativas. "
                    f"Tente novamente mais tarde ou coloque o TRAIN.sas7bdat, TRAIN_core.parquet "
                    f"ou FM DataV2.zip original em {cache} e execute novamente a última célula.") from exc
            delay = (5,15,45)[attempt]
            print(f"Falha temporária na aquisição de TRAIN. Nova tentativa em {delay} s.",flush=True)
            wait(delay)
