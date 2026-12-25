# Scientific LLM evaluation

**Can a grading rule detect claims that exceed the evidence?**

On ten scripted audit cases, the midpoint baseline accepted **four invalid claims**. The stricter grader rejected all seven invalid claims and accepted all three valid ones. This measures the rubric implementation only. No model was queried.

![Can a grading rule detect claims that exceed the evidence? Synthetic demonstration.](figure.png)

## Approach

Each fixture pairs an interval for a difference with a structured claim. Check bound order, direction, whether the interval touches zero and whether the design supports the causal wording. Compare with a baseline that only examines the midpoint. Inspect individual failure reasons.

[Executed notebook](walkthrough.ipynb) · [Analysis code](analysis.py) · [Tests](test_analysis.py) · [Input](data.csv) · [Output](results.csv)

## Data and assumptions

Twenty authored rows. lo and hi bound a difference. claim uses increase, decrease, uncertain or no effect. causal requests causal wording. expected is the reference decision, excluded from the grader. Results include accepted, baseline and a reason code.

## Reproduce the example

Use Python 3.12 in a virtual environment. Run these commands from the repository root. The script regenerates the example from its source and overwrites the two CSV files and chart.

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m pytest -q test_analysis.py
```

The notebook uses the same functions. Open it with a Jupyter client using that environment. Small numerical differences can occur across platforms.

## Interpretation limits

The audit fixtures rescale the same ten scenarios. They check invariance rather than generalization. Free-text extraction, effect size relevance and trial quality are outside this rubric. Randomization alone does not establish causality in real research.

---

[Jitendra Singh, PhD, MBA](https://github.com/jitendrasinghphd) · AI-assisted portfolio example using synthetic data. No employer, patient or proprietary records.
