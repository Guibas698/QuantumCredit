import hashlib
import io
import re
from functools import lru_cache
from zipfile import ZipFile
import pandas as pd
from config import ARCHIVES, INVENTORY, ROOT

@lru_cache(maxsize=1)
def archive():
    record = INVENTORY["08_10_consolidation"]
    data = (ARCHIVES / record["arquivo_original"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("Assinatura do consolidado divergente.")
    return data

@lru_cache(maxsize=20)
def table(name):
    with ZipFile(io.BytesIO(archive())) as source:
        return pd.read_csv(source.open(f"tabelas/{name}.csv"))

def questions():
    report = (ROOT / "docs/reports/STAGE_08_REPORT.md").read_text(encoding="utf8")
    return re.findall(r"^- \*\*(RQ\d+)_\w+:\*\* (.+)$", report, re.M)
