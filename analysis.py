"""Reproduce the synthetic study. Run from the repository root."""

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
    fig.text(0.95, 0.92, "SYNTHETIC DATA", color=GRAY, ha="right", fontsize=10)
    fig.text(0.045, 0.815, title, weight="bold", fontsize=21)
    for ax in (a, b):
        ax.grid(axis="y", color="#e6edf0")
    return fig, a, b


def finish(fig, note):
    fig.text(0.045, 0.032, note, fontsize=10, color=GRAY)
    fig.savefig("figure.png", dpi=135, facecolor="white")
    plt.close(fig)


"""An offline evaluator for structured scientific claims, with authored fixtures."""
import math


def cases():
    # Each interval is on the difference scale. Every case has a held-out twin.
    rows = []
    for split, factor in [("development", 1), ("audit", 2)]:
        for name, design, lo, hi, direction, causal, expected in [
            ("association", "observational", 1, 3, "increase", False, True),
            ("overclaim", "observational", 1, 3, "increase", True, False),
            ("crosses zero", "randomized", -2, 1, "decrease", False, False),
            ("reversed", "randomized", -4, -1, "increase", False, False),
            ("uncertainty", "randomized", -1, 3, "uncertain", False, True),
            ("negative effect", "randomized", -5, -2, "decrease", True, True),
            ("touches zero", "observational", 0, 2, "increase", False, False),
            ("no effect claim", "randomized", -2, 2, "no effect", False, False),
            ("invalid bounds", "randomized", 3, 1, "increase", False, False),
            ("uncertain cause", "randomized", -1, 2, "uncertain", True, False),
        ]:
            rows.append(
                [
                    split,
                    name,
                    design,
                    factor * lo,
                    factor * hi,
                    direction,
                    causal,
                    expected,
                ]
            )
    return pd.DataFrame(
        rows, columns="split case design lo hi claim causal expected".split()
    )


def judge(design, lo, hi, claim, causal):
    """Score a structured answer under a narrow prespecified rubric."""
    if (
        design not in ("randomized", "observational")
        or not all(map(math.isfinite, [lo, hi]))
        or lo > hi
    ):
        return "invalid evidence"
    direction = "increase" if lo > 0 else "decrease" if hi < 0 else "uncertain"
    if direction != claim:
        return "unsupported direction"
    if causal and (design != "randomized" or direction == "uncertain"):
        return "causal overclaim"
    return "pass"


def run():
    d = cases()
    d.to_csv("data.csv", index=False)
    d["reason"] = [
        judge(*row) for row in d[["design", "lo", "hi", "claim", "causal"]].values
    ]
    d["accepted"] = d.reason.eq("pass")
    # Weak comparator: check only the sign of the interval midpoint.
    d["baseline"] = d.claim == np.where(d.lo + d.hi > 0, "increase", "decrease")
    d.to_csv("results.csv", index=False)
    s = d[d.split == "audit"]
    fig, a, b = canvas(
        "05    /    Scientific AI evaluation",
        "Does a grader catch unsupported scientific claims?",
    )
    for ax, key, title in [
        (a, "baseline", "Midpoint sign alone"),
        (b, "accepted", "Interval and design checks"),
    ]:
        matrix = pd.crosstab(s.expected, s[key]).reindex(
            index=[False, True], columns=[False, True], fill_value=0
        )
        ax.grid(False)
        ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=7)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Reject", "Accept"],
            yticks=[0, 1],
            yticklabels=["Invalid", "Valid"],
            title=title,
            xlabel="Grader decision",
            ylabel="Reference",
        )
        for (i, j), v in np.ndenumerate(matrix.values):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v >= 4 else INK,
                fontsize=22,
            )
    finish(
        fig,
        "Counts for ten authored audit fixtures. This tests the grading code only. No language model was queried or ranked.",
    )
    return s[["case", "expected", "baseline", "accepted", "reason"]]


if __name__ == "__main__":
    print(run().to_string(index=False))
