# Scientific Evidence Retrieval Benchmark

## Can a language model judge a claim once it finds the right figure?

**Retrieval succeeded on 22 of 24 claims. FLAN-T5-small gave six correct verdicts.** Supplying the intended passage for every claim left that score unchanged. For example, the model accepted day 27 as the rotarod test date even though the passage specifies day 28.

![Free and restricted model verdicts](verdicts.png)

[Evaluation design and rubric](EVALUATION.md) · [Model responses](responses.csv) · [Error analysis](review.csv) · [Scoring code](verify.py) · [Tests](test_verify.py)

This exploratory benchmark uses 24 AI-assisted test claims about eight figure summaries from my first-author iScience paper. The comparison uses one quantized model. The original lookup exercise below evaluates retrieval alone.

## Original eight-question retrieval baseline

**Can a retrieval system point to the right figure?**

The baseline matched **seven of eight** questions and abstained on motor coordination. Figure 8 lists the rotarod test, but the query shares no terms with the indexed summary.

![Can a retrieval system point to the right figure?](figure.png)

[Notebook](walkthrough.ipynb) · [Analysis](analysis.py) · [Tests](test_analysis.py) · [Input](data.csv) · [Results](results.csv)

## Study Data

Singh, Tiwari, Sharma & Shukla (2026), [Astrocytic mitochondria restore neuronal bioenergetics and function in Parkinson disease models](https://doi.org/10.1016/j.isci.2026.118138), *iScience* 29, 118138. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I used the eight published figure legends to create short evidence summaries and one evaluation question per figure. The reference column identifies the source figure.

## Method

Fit TF-IDF on evidence summaries only. Retrieve the figure with the highest cosine similarity for each question. Abstain on ties or zero overlap. Use the omitted synonym as a test case for a future semantic retriever.

## Interpretation

The questions and summaries were authored together. This tests citation retrieval on one article. It does not measure an LLM’s accuracy or validate generated answers.

## Reproduce the analysis

Use Python 3.12 in a virtual environment from the repository root. The included data are sufficient to regenerate results.csv and figure.png.

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m pytest -q test_analysis.py
```

The executed notebook uses the same analysis. Small numerical differences can occur across platforms.

---

[Jitendra Singh, PhD, MBA](https://github.com/jitendrasinghphd) · AI-assisted portfolio analysis of published material.
