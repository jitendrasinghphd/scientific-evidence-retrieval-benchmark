import pandas as pd
import pytest
from verify import retrieve, score, tasks


def logs():
    return pd.read_csv("responses.csv",keep_default_na=False)


def test_no_gold_fields_in_model_inputs():
    assert all(set(task) == {"mode","id","retrieved","prompt"} for task in tasks())
    for task in tasks():
        assert task["id"] not in task["prompt"].split()


def test_tie_and_no_overlap():
    p = pd.DataFrame(dict(figure=[1,2],passage=["test signal","test signal"]))
    assert retrieve(p, ["signal","brain"]).tolist() == [0,0]


@pytest.mark.parametrize("change", ["drop","duplicate","edit"])
def test_reject_changed_log(change):
    rows = logs()
    if change == "drop":
        rows = rows.iloc[1:]
    elif change == "duplicate":
        rows = pd.concat([rows,rows.iloc[:1]])
    else:
        rows.loc[0,"prompt"] = "different question"
    with pytest.raises(ValueError):
        score(rows)


def test_invalid_output_counts_as_error():
    rows = logs()
    rows.loc[rows.id.eq("A1"),"response"] = "some unrelated text"
    d = score(rows).query("id == 'A1'")
    assert d.answer.eq("invalid").all() and not d.correct.any()


def test_counts_against_stored_log():
    d = score(logs())
    assert d.groupby(["mode","reference"]).size().tolist() == [8]*9
    assert d.query("mode == 'given'").citation.all()
    assert d.groupby("mode").joint.sum().eq(6).all()
    assert d.groupby("mode").citation.sum().to_dict() == dict(character=22,given=24,word=22)
