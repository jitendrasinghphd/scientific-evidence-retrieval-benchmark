from analysis import *


def test_fixtures():
    for r in cases().itertuples():
        assert (judge(r.design, r.lo, r.hi, r.claim, r.causal) == "pass") == r.expected


def test_boundary():
    assert judge("randomized", -1, 0, "uncertain", False) == "pass"
    assert judge("randomized", np.nan, 1, "uncertain", False) == "invalid evidence"


def test_direction_symmetry():
    for k in [0.01, 1, 100]:
        assert judge("observational", -2 * k, -k, "decrease", False) == "pass"
        assert judge("observational", k, 2 * k, "increase", True) == "causal overclaim"
