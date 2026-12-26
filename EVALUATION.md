# Finding a figure and judging a claim are separate tasks

**A search hit can hide an interpretation error.** For example, case B8 retrieved Figure 8 correctly. The claim assigned the rotarod test to day 27. The passage placed social interaction on day 27 and the rotarod test on day 28. FLAN-T5-small answered “yes” even when supplied with the intended passage.

[Claims and reference rationales](claims.csv) · [Evidence](passages.csv) · [Raw model responses](responses.csv) · [Error review](review.csv) · [Per-label metrics](verdict_metrics.csv)

![Confusion matrices for two decoding methods](verdicts.png)

## Study Data

The eight short passages paraphrase figure legends from [Singh et al., iScience, 2026](https://doi.org/10.1016/j.isci.2026.118138), Figures 1–8. The 24 evaluation claims are AI-assisted test items constructed for this project. Each passage has one supported claim, one contradiction and one claim that the passage cannot resolve. The reference rationale concerns the supplied passage only. A deliberately incorrect claim is a test item, never a reported finding.

## Scoring rubric

| Label | Decision rule | Example |
|---|---|---|
| yes | The passage supports every material detail. | Figure 5 uses Sholl analysis to count dendritic intersections. |
| no | A specific detail conflicts with the passage. | Figure 6 gives 20× magnification while the claim says 40×. |
| unknown | Neither the statement nor its opposite follows from the passage. | The mention of oxygen consumption gives no basis for claiming a twofold change. |
| invalid | The decoded response falls outside the three permitted labels. | A fragment such as “if not verified” receives no credit. |

## Evaluation design

- **Retrieval.** Fit TF-IDF on passages alone. Compare word features with English stop-word removal against within-word character n-grams of length 3–5. Use the highest cosine similarity and abstain on ties or no overlap. Citation accuracy measures agreement with the designated source figure.
- **Control.** Supply the intended passage directly to separate retrieval failures from interpretation errors. All modes use the same claims. The original eight-question lookup task remains separate.
- **Inference.** Run [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) locally using [quantized ONNX weights](https://huggingface.co/Xenova/flan-t5-small) on CPU. The model receives only the passage, claim and instructions. Identical prompts reuse one deterministic result. The 72 logged conditions correspond to 26 unique prompts and 24 unique claims.
- **Generation.** Greedy decoding stops at EOS or eight tokens. Trim whitespace, lowercase and remove trailing periods. Count every other unmatched answer as incorrect, including truncated outputs. As a follow-up diagnostic, choose the largest first-token score among the three single-token labels. This second method enforces output format.
- **Metrics.** Score verdicts against the original reference even if retrieval failed. Joint success requires both the designated figure and the correct verdict. Macro F1 averages over the three target labels with zero for undefined scores. An unsupported acceptance is a “yes” on a contradicted or unresolved claim.

## Findings

| Evidence supplied | Intended figure | Correct free verdict | Joint success | Restricted verdict correct |
|---|---:|---:|---:|---:|
| Reference passage | 24/24 by design | 6/24 | 6/24 | 7/24 |
| Word retrieval | 22/24 | 6/24 | 6/24 | 7/24 |
| Character retrieval | 22/24 | 6/24 | 6/24 | 7/24 |

For word retrieval, ten free responses were invalid and seven of the 16 unsupported or contradicted claims received “yes.” Restricting the output removed formatting errors but increased unsupported acceptances to 11 of 16. Macro F1 fell from 0.190 to 0.179. Always answering “yes” would score 8/24 on accuracy. Neither decoding method cleared that baseline.

For scientific review I would require a supporting quotation and human verification of numerical, time-point and species claims. Fixing retrieval alone cannot explain the errors in this run.

## Limits

This is a diagnostic case study on one paper with co-designed claims and evidence, one small model and a short output budget. It has no blinded second reviewer or independent paper set. The results apply to this configuration. An external evaluation would freeze the rubric and prompts before testing separately annotated papers.

## Reproduce

Run in a clean Python 3.12 environment at the repository root. The saved logs allow scoring without downloading weights.

```bash
python -m pip install -r requirements-review.txt
python verify.py
python plot_verdicts.py
python -m pytest -q test_verify.py
```

For fresh inference, run `python infer.py` before scoring. This replaces responses.csv locally. The script checks the tokenizer and model file digests before use. Quantized CPU outputs may vary across hardware.
