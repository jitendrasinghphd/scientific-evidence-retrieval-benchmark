"""Reproduce the study analysis. Run from the repository root."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SEA, GOLD, RED, GRAY = "#142f49", "#007f78", "#c77b17", "#bd4961", "#637789"


def canvas(kicker, title):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlepad": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c7d4dc",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.axisbelow": True,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6))
    fig.subplots_adjust(left=0.093, right=0.95, top=0.70, bottom=0.18, wspace=0.33)
    fig.text(0.045, 0.92, kicker.upper(), color=SEA, weight="bold", fontsize=11)
    fig.text(0.95, 0.92, "STUDY DATA", color=GRAY, ha="right", fontsize=10)
    fig.text(0.045, 0.815, title, weight="bold", fontsize=21)
    for ax in (a, b):
        ax.grid(axis="y", color="#e6edf0")
    return fig, a, b


def finish(fig, note):
    fig.text(0.045, 0.032, note, fontsize=10, color=GRAY)
    fig.savefig("figure.png", dpi=135, facecolor="white")
    plt.close(fig)


from sklearn.feature_extraction.text import TfidfVectorizer


def rank(x):
    model = TfidfVectorizer(stop_words="english")
    docs = model.fit_transform(x.evidence)
    scores = (model.transform(x.question) @ docs.T).toarray()
    ids = x.figure.to_numpy()
    rows = []
    for gold, row in zip(ids, scores):
        hits = ids[row == row.max()]
        prediction = hits[0] if row.max() > 0 and len(hits) == 1 else None
        rows.append(
            [
                gold,
                prediction,
                row.max(),
                (
                    "abstain"
                    if prediction is None
                    else ("correct" if prediction == gold else "wrong")
                ),
            ]
        )
    return (
        pd.DataFrame(rows, columns=["reference", "retrieved", "score", "outcome"]),
        scores,
    )


def run():
    x = pd.read_csv("data.csv")
    r, s = rank(x)
    r.to_csv("results.csv", index=False)
    fig, a, b = canvas(
        "05    /    Scientific AI evaluation",
        "Can a search system cite the right figure?",
    )
    a.grid(False)
    a.imshow(s, cmap="GnBu", vmin=0, vmax=1)
    a.set(
        xticks=range(8),
        xticklabels=x.figure,
        yticks=range(8),
        yticklabels=x.figure,
        title="Question–figure similarity",
        xlabel="Retrieved candidate",
        ylabel="Expected figure",
    )
    b.barh(x.figure, r.score, color=SEA)
    b.set(
        yticks=x.figure,
        xlim=(0, 1),
        title="Strongest match per question",
        xlabel="Cosine similarity",
        ylabel="Question",
    )
    b.invert_yaxis()
    finish(
        fig,
        "Singh et al. / iScience 2026    •    Eight authored questions. A zero score triggers abstention. No language model was scored.",
    )
    return r


if __name__ == "__main__":
    print(run().head())
