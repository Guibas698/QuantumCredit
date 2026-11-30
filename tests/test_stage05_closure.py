from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage05_closure as closure


def test_five_archives():
    spec, reports = closure.verify_inputs()
    assert len(reports) == 5 and spec["splits"]["dev"]["n"] == 191072
    assert sum(v["n"] for k,v in spec["splits"].items() if k != "dev") == 71957


def test_align_all_q4():
    a = pd.Series([.3,.2], index=["c","b"])
    b = pd.Series([.1], index=["a"])
    index = pd.Index(["a","b","c"])
    assert closure.aligned_q4([a,b],index).tolist() == [.1,.2,.3]
    with pytest.raises(ValueError): closure.aligned_q4([a],index)
    with pytest.raises(ValueError): closure.aligned_q4([a,b,b],index)
    with pytest.raises(ValueError): closure.aligned_q4([a,b],pd.Index(["a","b","d"]))


def test_future_splits_reject_other_order():
    class Data:
        split_hashes = {"selection":{"n":3,"ordered_sha256":"a"}}
    with pytest.raises(ValueError):
        closure.verify_splits(Data(), {"splits":{"selection":{"n":3,"ordered_sha256":"b"}}})
