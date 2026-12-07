# Outputs

The [repository README](../README.md) gives both CPU reproduction procedures.

## Repeated-study bundle

The [repeated-study directory](repeated-study/) contains the 306-condition,
158,052-record bundle. Join `review_counts.jsonl.gz` to `conditions.json` by
the count row's `condition` and the manifest row's `id`. The count fields
`multiset_tp` and `tp` represent Protocols B and A respectively.
`scores.json` preserves the original field names, `multiset_f1` (B) and
`raw_f1` (A). The historical registries retain their original score semantics,
with local filenames removed from provenance fields. Join paired observations
within the same target domain, split and task using `review_cluster`.

The separate statistical analysis also includes 12 Food `dev244` conditions
(two objectives, three seeds, English/Swahili, 244 rows each). Those 2,928
extra review-linked records are outside the package pending confirmation of
redistribution terms for the specific artifacts. The 318-condition analysis
therefore covers 160,980 records in total. The M-ABSA Hugging Face card
declares Apache-2.0. The paper traces Food to the upstream OATS Amazon
FineFood corpus, whose repository gives a citation request and no explicit
redistribution terms. The companion code license covers the code.
[M-ABSA dataset card](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA/blob/main/README.md)
[M-ABSA paper](https://aclanthology.org/2025.emnlp-main.128/)
[OATS repository](https://github.com/RiTUAL-MBZUAI/OATS-ABSA)

## Earlier single-run Protocol A bundle

`historical-protocol-a/recorded_results.json.gz` carries 142 ordered count
groups, frozen confidence intervals, and numeric group and cross-domain
summaries. Each count row is just the observed `[tp, predicted, gold]` for
the study's historical matcher. Group metadata identifies its condition
and the arrays carry no source identifiers, review text, annotations,
prediction text, or paths. Two single-run within-domain groups have only
their recorded F1. The bundled script checks available counts and verifies
the frozen fixed-model intervals. For the complete 36-condition historical
transfer grid it reproduces **24.52 F1 under Protocol A**. The separately
archived Protocol B rescoring of the 36 conditions gives **22.56 F1** and is
retained in the private study evidence outside this bundle. The historical
bundle contains the Protocol A counts for this grid.

The flat files below preserve the earlier test results and cited M-ABSA
table values in their original paper-table numbering.

All results are on the **test** split, for **3 domains** (Food, Laptop, Phone) x
**6 languages** (en, de, fr, ar, hi, sw) x **2 tasks** (TASD, UABSA), giving 18
domain-language groups per task and 36 groups per system.

## Files

| File                      | Contents                                                                                                                                 |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `per_group_scores.csv`    | 288 rows: one per system x domain x language x task. Raw precision, recall and F1, sample counts, format failures and empty predictions. |
| `summary_means.json`      | Aggregated means per system, domain and task, including the six-language and five-language (excluding English) variants.                 |
| `dataset_statistics.json` | Sentence, aspect and implicit-aspect counts per domain and split, from the pinned repository revision.                                   |
| `error_analysis.json`     | Diagnostic label counts over all 18,912 QLoRA predictions, overall and per task, with the classification priority order.                 |

## Composition of `per_group_scores.csv`

8 systems x 36 groups = 288 rows. The `origin` column separates them:

- **108 rows, `origin = this repository`** — the three strategies compared here:
  `Qwen3-4B zero-shot`, `Qwen3-4B three-shot` and `Qwen3-4B QLoRA`.
- **180 rows, `origin = M-ABSA paper (published)`** — five baselines taken from
  the M-ABSA paper: `mT5-base fine-tuned` and the zero-shot `Gemma-2`,
  `Llama-3.1`, `Mistral` and `Qwen-2.5` results.

`provenance` carries the same distinction in raw form (`experiment` versus
`M-ABSA published result`) for anyone joining against other tooling.

Published rows are **cited values, not local reproductions**. They are included
so the comparison can be re-derived from one file. Do not treat them as
outputs of this code. Their `sample_count`, `format_failures` and
`none_predictions` cells are blank because those quantities are not published in
usable form; the M-ABSA paper prints slightly different sentence counts than the
pinned repository revision, and that difference is disclosed in the paper's
limitations section.

Two F1 columns are present:

- **`raw_f1`** — historical local Protocol A and cited published F1.
  The published rows come from the published table, whose matching branch
  is unverified.
- **`fixed_f1`** — the evaluator's repaired score, kept for completeness and
  **not** used anywhere in the paper.

## Where each file maps in the paper

| Paper element                         | Source                                        |
| ------------------------------------- | --------------------------------------------- |
| Table I, dataset subsets              | `dataset_statistics.json`                     |
| Table II, QLoRA training/generation settings | `src/clabsa/constants.py` / `configs/qlora.json` |
| Table III, TASD six-language means    | `summary_means.json` / `per_group_scores.csv` |
| Table IV, UABSA six-language means    | `summary_means.json` / `per_group_scores.csv` |
| Table V, QLoRA TASD by language/domain | `per_group_scores.csv`                       |
| Table VI, QLoRA UABSA by language/domain | `per_group_scores.csv`                    |
| Figure 4, baseline-difference heatmap | `per_group_scores.csv`                        |
| Section VI error analysis             | `error_analysis.json`                         |

## Cross-check

Averaging `raw_f1` over the six languages reproduces the headline means in the
paper exactly:

| System               | TASD  | UABSA |
| -------------------- | ----- | ----- |
| Qwen3 zero-shot      | 12.89 | 26.39 |
| Qwen3 three-shot     | 14.49 | 30.33 |
| Qwen3 QLoRA          | 34.51 | 45.06 |
| mT5-base (published) | 25.93 | 43.52 |

That check is what makes these files trustworthy as a record: the reported
numbers are an average of the per-group values, not an independent figure.
