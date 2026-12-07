# Memory-Efficient Cross-Lingual and Cross-Domain ABSA

Experiment code for **Memory-Efficient Cross-Lingual and Cross-Domain
Aspect-Based Sentiment Analysis of E-Commerce Reviews**.

The study asks how far English-only training can support structured extraction
across languages and product domains. The documented Qwen QLoRA workloads
completed on one RTX 3070 Ti with 8 GB VRAM. The mT5 and Gemma runs used cloud
GPUs. This repository contains experiment code and numerical records.

## What was evaluated

| Comparison | English training | Evaluation | Seeds |
|---|---|---|---|
| Qwen3-4B QLoRA and reproduced mT5-base | Food, Laptop, Phone; TASD and UABSA | Each domain in six languages | 13, 42, 87 |
| Gemma-4-E4B-it QLoRA | Laptop UABSA | Six languages | 13, 42, 87 |
| Qwen original versus empty-label-weighted loss | Food and Phone UABSA | Six languages | 13, 42, 87 |
| Repeated cross-domain Qwen comparison | Reuse the preceding Food/Phone adapters | Food to Phone and Phone to Food; English/Swahili; both objectives | 13, 42, 87 |
| Earlier Qwen zero-shot, three-shot and QLoRA | No examples / three examples / full English split | Three domains, two tasks, six languages | One fitted adapter per task/domain |
| Earlier complete cross-domain Qwen grid | Reuse three earlier UABSA adapters | All six directed domain pairs in six languages | One run |

Languages are English (`en`), German (`de`), French (`fr`), Arabic (`ar`),
Hindi (`hi`) and Swahili (`sw`). English test results measure the training
language; the other five measure cross-lingual transfer. TASD predicts target,
category and sentiment; UABSA omits the category. Domain transfer uses UABSA
because its output schema is shared across domains.

## Results

Tables show F1 on a 0–100 scale. Scores pool tuple counts within each condition.
Reported means give equal weight to languages and fitted seeds, and to domains
where the row includes multiple domains.

| Repeated test comparison | Protocol B (principal) | Protocol A (historical matching) |
|---|---:|---:|
| Qwen3-4B, TASD / UABSA | 33.10 / 44.02 | 34.39 / 45.59 |
| Reproduced mT5-base, TASD / UABSA | 22.27 / 30.44 | 23.97 / 32.47 |
| Laptop UABSA, Qwen / Gemma | 54.23 / 61.64 | 56.08 / 64.02 |
| Food UABSA, original → weighted | 38.12 → 44.69 | 39.08 → 45.78 |
| Phone UABSA, original → weighted | 39.71 → 40.48 | 41.61 → 42.43 |
| English/Swahili Food↔Phone UABSA, original → weighted | 6.42 → 7.54 | 7.56 → 8.74 |

The earlier single-run Protocol A Qwen QLoRA means were 34.51 TASD and 45.06
UABSA. The earlier complete cross-domain grid averaged **24.52 F1 under
Protocol A** and **22.56 F1 under Protocol B** across 36 conditions. The B
value comes from an archival rescoring of the 36 conditions retained in the
private study evidence outside this bundle. The packaged historical CPU recipe
below reproduces the Protocol A result.

## Reproduce recorded results on CPU

Release `v1.0.0` defaults to Protocol B and passes 75 tests. Start the recipes
below from the root of the `v1.0.0` source checkout or extracted Git archive.
The repeated recipe changes into `src/` as shown. These recipes require Python
3.10 or newer. The benchmark checkout, model downloads and GPU libraries are
unnecessary here.

### Earlier single-run Protocol A

```bash
python -B scripts/reproduce_results.py
python -m pip install numpy
python -B scripts/reproduce_results.py --bootstrap
```

The script checks 142 saved count groups and recomputes historical aggregates.
The bootstrap verifies the three frozen 2,000-draw paired intervals for
fixed-model review sampling. Two earlier within-domain groups are available
as published summaries only. Published M-ABSA aggregate rows are cited values.
See the data inventory in [outputs/README.md](outputs/README.md).

### Repeated Protocol B

```bash
cd src
python -B -m clabsa verify-recorded --results ../outputs/repeated-study
python -B -m clabsa verify-recorded --results ../outputs/repeated-study --protocol A
cd ..
```

Both commands verify the checksums and recompute the two F1 scores for all 306
conditions from 158,052 recorded count rows. The `means` field follows the
selected protocol and `means_by_protocol` shows both. The bundle covers Qwen,
mT5, Gemma, weighting, repeated transfer and Phone development conditions.
The statistical analysis also used 12 Food `dev244` conditions (2,928 rows),
for a total of 318 conditions and 160,980 rows. Those additional rows and the
full paired inferential workflow are outside this bundle. See the artifact
scope and licensing notes in [outputs/README.md](outputs/README.md).

## Repeated experiments

From `src/`, the default stage prints a CPU-only plan:

```bash
python -B -m clabsa experiment --model qwen
python -B -m clabsa experiment --model mt5
python -B -m clabsa experiment --model gemma
```

The installed `clabsa experiment` CLI exposes GPU train and evaluate stages.
Use separate model-family environments and choose the recorded versions in
[environments.md](environments.md). Each fit uses an isolated job directory.
Gemma requires model access and a compatible runtime. Use `--protocol A`
to score historical matching on evaluation while retaining the same predictions.
The evaluator writes separate score files for A and B. The mT5 development
checkpoint-selection criterion remains the recorded Protocol A.

Weighted Qwen training keeps every review and multiplies the mean answer-token
loss by 0.25 when its gold tuple list is empty. Nonempty reviews, including
implicit `NULL` targets, retain weight one. Microbatch one prevents the review
weight from being normalized away.

Repeated transfer uses existing Food and Phone UABSA adapters, with two
directions, two languages and three seeds per objective. The `--cross-domain`
option uses these adapters from the directory selected by `--adapter-root`.

### Checkpoints and interrupted work

Rerun the same command to resume. Each job has an isolated output directory and
an immutable configuration identity. Resume checkpoints include optimizer,
scheduler, random state, training step and file hashes; a checkpoint is eligible
only after its completion record verifies. Final model files receive a separate
completion record. Inference flushes each prediction to disk, checks the saved
prefix against the pinned test split and continues after that prefix.

Keep completed model directories if further inference is needed. Scores alone
cannot regenerate predictions. Back up completed results separately from the
larger training checkpoints. A local flush does not establish that a mounted
cloud drive has synchronized, so retain an independent downloaded backup.

Only one worker can enter a job directory. A hard process termination can leave
`worker.lock`; remove it only after confirming that its previous worker has
stopped. Incomplete checkpoints are never used, and the runner refuses to
silently restart training when checkpoint directories exist but none verifies.

### What can be verified

| Verification | Evidence and scope |
|---|---|
| Recorded results | The CPU commands recompute historical Protocol A and both repeated-protocol means from shipped counts. The historical Protocol B mean comes from the archival rescoring. Prediction SHA-256 identities record provenance. |
| Sampled behavioural agreement | The earlier package check matched 3,132 Food UABSA seed-13 output conversions to recorded tuple text, selected Protocol A scoring shards, and one blank-TASD check. |
| Unit tests | Parsing, prompting, scoring, selected data handling, experiment scope, recovery and loss weighting. The loss test uses PyTorch on CPU. |
| Prediction regeneration | Requires the original trained weights. The package contains no fitted adapters, full mT5 checkpoints, raw generations or per-review prediction text. |
| Full training replay | The study used model-specific launchers. The packaged runner reimplements their protocols and has completed CPU tests. A full GPU replay through it is unverified. The package supplies selected configs and six weighted-Qwen argument snapshots. Full Gemma training arguments and its historical runner snapshot are missing from the results archive. |

## Frozen prompting and earlier experiments

The original prompting protocol remains `M1-ZS-P04`. Demonstrations are fixed
English training indices: Food `[13, 32, 44]`, Laptop `[135, 185, 37]`, Phone
`[4, 7, 12]`. No target-language demonstrations or test-based prompt tuning are
used.

`train` retains the earlier single-run configuration: initialization seed 13,
Trainer seed 42 and the historical constant scheduler. The repeated
`experiment` command uses matching initialization/data seeds and a linear
scheduler. Neither command silently substitutes one protocol for the other.

## Metric and provenance

### Original complete cross-domain grid

The `historical-transfer` GPU command evaluates all six directed domain pairs
in six languages (36 full-test conditions). The prompt uses the target domain
and the adapter comes from the source. To match the historical scoring rule,
select `--protocol A`. Numerical reproduction from the supplied counts uses
the CPU script above.

### Parsed exact-tuple matching

Protocol B is the default for `run`, `evaluate`, `experiment` evaluation,
`historical-transfer` and `verify-recorded`. Within each review, each tuple
contributes the minimum of its predicted and gold multiplicities. Protocol A
uses the released evaluator's non-consuming membership rule and can credit
duplicate predictions beyond their gold multiplicity. Both pool predicted,
gold and matched tuple counts to compute micro precision, recall and F1.
Edit-distance span repair is a separate historical diagnostic.

The default blank-TASD convention maps blank predictions and gold strings to
zero tuples. The `--released-empty-tasd` flag for `run` and `evaluate` exercises
the upstream empty-string sensitivity. An annotated `NULL` opinion remains
a tuple. Malformed chunks may parse to the same all-empty tuple on both sides,
which can earn a capped match under Protocol B. In the 318-condition archive,
21 records received one such credit (15 test, six Food development).
Subtracting those credits with fixed denominators shifted the worst test
condition by 0.1345 F1 points and the worst development condition by 0.7018.
Principal aggregate rankings held. These are diagnostic values. Canonical B
retains the pinned parser and its sentinel credits.

To score your own `run` output on CPU, use `evaluate --predictions` with the
directory containing `<domain>/<language>/<task>.jsonl`. Use `--protocol A`
to request historical scoring. The input files are read in place.

Model and dataset revisions are pinned in `src/clabsa/constants.py`. Recorded
protocol settings, data hashes and the Food development selection IDs are in
`configs/recorded-study/`. Each rerun records its own installed versions and
prediction hashes. A changed training identity requires a new output directory.

The pinned English train/development/test counts are Food 1278/312/522, Laptop
1264/326/532 and Phone 1276/307/522. M-ABSA's printed table lists different Food
development and Phone train/test counts; runs here consistently use the pinned
repository. Food denotes food-product reviews, not the Restaurant domain.

The recorded causal-model training helper converts annotations through tuple
text before constructing JSON. Its comma/parenthesis parsing and whitespace
stripping differ from direct annotation-to-JSON conversion on 10 of 3,818 English training reviews for each task (zero Food, one Laptop,
nine Phone). The discrepancy concerns training supervision. Evaluation uses
its own gold-tuple scoring path. The original and weighted
Qwen runs share this behavior. It is retained explicitly in
recorded_training_answer for replication; its independent effect was not
tested. A different serializer is a changed training protocol, not a correction
that can be applied to the saved predictions.

Five of those reviews contain delimiter-bearing targets; the other five differ
only by field whitespace normalization. The record is in
configs/recorded-study/training_transport_audit.json. Frozen prompt fingerprints
cover both tasks in all three domains.

## Files and sources

- `src/clabsa/`: data, frozen prompts, training, inference and scoring.
- `configs/`: earlier settings and recorded repeated-study protocols.
- `outputs/`: numerical summaries and independently checked repeated-study counts.
- `tests/`: CPU checks of parsing, prompts, scoring, scopes and loss weighting.

M-ABSA data and evaluator: [official repository](https://github.com/swaggy66/M-ABSA)
and [paper](https://aclanthology.org/2025.emnlp-main.128/).
Model identities: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
[mT5-base](https://huggingface.co/google/mt5-base),
[Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it).
Code license: MIT. Data and model weights retain their providers' licenses and
are obtained separately. Citation metadata is in `CITATION.cff`.
