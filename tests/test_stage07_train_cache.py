import sys
from pathlib import Path
from zipfile import ZipFile
import zlib

import pytest
import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import stage07_train_cache as c


@pytest.mark.parametrize("code,count",[ (503,4),(403,1) ])
def test_http_errors(tmp_path,monkeypatch,code,count):
    response = requests.Response()
    response.status_code = code
    calls = []
    def unavailable(cache):
        calls.append(cache)
        raise requests.HTTPError(response=response)
    monkeypatch.setattr(c.base,"TrainData",unavailable)
    waits = []
    with pytest.raises(RuntimeError if code==503 else requests.HTTPError):
        c.load_train(tmp_path,[],wait=waits.append)
    assert len(calls)==count and waits==([5,15,45] if code==503 else [])


def test_recovers_after_503(tmp_path,monkeypatch):
    response = requests.Response()
    response.status_code = 503
    responses = [requests.HTTPError(response=response),"restored"]
    def load(cache):
        v=responses.pop(0)
        if isinstance(v,Exception):
            raise v
        return v
    monkeypatch.setattr(c.base,"TrainData",load)
    assert c.load_train(tmp_path,[],wait=lambda s:None)=="restored"


@pytest.mark.parametrize("source",["sas","zip","core"])
def test_verified_local_sources(tmp_path,monkeypatch,source):
    cache = tmp_path/"drive"
    raw = b"fixture"
    sha=c.base.digest(raw)
    spec = dict(arquivo="original.zip",membro="src/train",bytes=len(raw),crc=zlib.crc32(raw))
    monkeypatch.setitem(c.prep.data.SPEC,"TRAIN",spec)
    monkeypatch.setitem(c.prep.AUDIT,"TRAIN",dict(sas={"sha256_membro_extraido":sha},
                                                  parquet_core={"parquet_sha256":sha}))
    if source=="sas":
        (tmp_path/"TRAIN.sas7bdat").write_bytes(raw)
    elif source=="zip":
        with ZipFile(tmp_path/"original.zip","w") as z:
            z.writestr("src/train",raw)
    else:
        (tmp_path/"TRAIN_core.parquet").write_bytes(raw)
        monkeypatch.setattr(c,"CoreTrainData",lambda path:path.read_bytes())
    def use_cache(folder):
        assert c.prep.read_json(folder/"TRAIN.json")["sha256_membro_extraido"]==sha
        return (folder/"TRAIN.sas7bdat").read_bytes()
    monkeypatch.setattr(c.base,"TrainData",use_cache)
    assert c.load_train(cache,[tmp_path])==raw
