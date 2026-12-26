"""Retrieve evidence and score model outputs. No model download needed for replay."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["yes", "no", "unknown"]


def retrieve(passages, queries, char=False):
    opts = dict(analyzer="char_wb", ngram_range=(3,5)) if char else dict(stop_words="english")
    vec = TfidfVectorizer(**opts)
    index = vec.fit_transform(passages.passage)
    scores = (vec.transform(queries) @ index.T).toarray()
    best = scores.max(axis=1)
    tied = np.isclose(scores, best[:, None]).sum(axis=1) > 1
    ids = passages.figure.to_numpy()[scores.argmax(axis=1)]
    return np.where(tied | (best == 0), 0, ids)


def tasks():
    p = pd.read_csv("passages.csv")
    cases = pd.read_csv("claims.csv")
    lookup = p.set_index("figure").passage.to_dict()
    for mode in ["given", "word", "character"]:
        ids = cases.figure if mode == "given" else retrieve(p, cases.claim, mode=="character")
        for row, figure in zip(cases.itertuples(), ids):
            evidence = lookup.get(figure, "No passage retrieved.")
            prompt = (f"Evidence: {evidence}\nClaim: {row.claim}\n"
                      "Does the evidence support the claim? Answer yes if supported, "
                      "no if contradicted, or unknown if there is insufficient information.")
            yield dict(mode=mode, id=row.id, retrieved=figure, prompt=prompt)


def score(raw):
    expected = pd.DataFrame(tasks())
    keys = ["mode","id","retrieved","prompt"]
    paired = expected.merge(raw[keys+["response","constrained"]], on=keys, how="outer",
                            indicator=True, validate="one_to_one")
    if not paired._merge.eq("both").all() or paired.response.isna().any():
        raise ValueError("Stored prompts or outputs are incomplete or inconsistent")
    d = paired.merge(pd.read_csv("claims.csv"), on="id", validate="many_to_one")
    cleaned = d.response.str.strip().str.lower().str.rstrip(".")
    d["answer"] = cleaned.where(cleaned.isin(LABELS), "invalid")
    d["correct"] = d.answer.eq(d.reference)
    d["citation"] = d.retrieved.eq(d.figure)
    d["joint"] = d.correct & d.citation
    d["unsupported_yes"] = d.answer.eq("yes") & d.reference.ne("yes")
    return d.drop(columns="_merge")


def run():
    d = score(pd.read_csv("responses.csv", keep_default_na=False))
    d["forced_correct"] = d.constrained.eq(d.reference)
    if not d.constrained.isin(LABELS).all():
        raise ValueError("Invalid constrained output")
    rows = []
    for mode, part in d.groupby("mode"):
        for method in ["answer", "constrained"]:
            report = classification_report(part.reference, part[method], labels=LABELS,
                                       zero_division=0, output_dict=True)
            for label in LABELS + ["macro avg"]:
                rows.append(dict(mode=mode, method=method, label=label, **report[label]))
        print(mode, part[["citation","correct","joint","unsupported_yes"]].sum().to_dict())
        print(confusion_matrix(part.reference, part.answer, labels=LABELS+["invalid"]))
        print("Restricted choice:", part.forced_correct.sum(), report["macro avg"])
    pd.DataFrame(rows).to_csv("verdict_metrics.csv", index=False, float_format="%.5f")
    d.drop(columns="prompt").to_csv("review.csv", index=False)
    return d


if __name__ == "__main__":
    run()
