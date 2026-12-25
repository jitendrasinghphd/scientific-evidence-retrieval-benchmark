import pytest
from analysis import *

x = pd.read_csv("data.csv")
r = pd.read_csv("results.csv")


def test_0():
    assert rank(x)[0].outcome.value_counts().to_dict() == {"correct": 7, "abstain": 1}


def test_1():
    z = x.copy()
    z.question = "zxxyy"
    assert rank(z)[0].outcome.eq("abstain").all()


def test_2():
    z = x.copy()
    z.loc[1, "evidence"] = x.evidence[0]
    assert rank(z)[0].outcome[0] == "abstain"
