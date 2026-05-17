# Kaputt2 OTS-VLM Submission — VAND 4.0 Retail Track (CVPR 2026)

Off-the-Shelf VLM submission to the
[CVPR 2026 VAND 4.0 Retail Track](https://sites.google.com/view/vand4-cvpr2026/challenge)
on the Kaputt2 dataset.

| Metric | Kaputt2 test (sub04) |
| --- | --- |
| **AP_any** (primary) | **0.6188** |
| AUROC | 0.7972 |
| Recall @ 50% Precision | 0.6843 |
| Recall @ 1% FPR | 0.1583 |
| Captures evaluated | 10,000 |

**Author:** Rahul Vippala (Independent Researcher,
[rvippala@umass.edu](mailto:rvippala@umass.edu))
**Codabench login:** `rahulvippala` &nbsp;·&nbsp; **Final submission ID:** `732561`
**Technical report:** [`tech_report.pdf`](tech_report.pdf)
**Scenario:** No training, with references — fully Off-the-Shelf VLM.

## What the pipeline is

A frozen `google/gemini-3.1-pro-preview` (via OpenRouter) is used as a
black-box scoring function. For each query capture we run three
decorrelated query pipelines, pool their self-consistency samples with
integer replication weights (3:2:1), apply a top-2 + confidence-shrink
aggregator over the seven Kaputt defect categories, zero out the rare
`spillage` category, and rank-blend the result against a
max-over-categories auxiliary signal at $w=0.22$.

```
Kaputt2 test query crop + reference crops
                  |
        +---------+---------+
        |         |         |
        v         v         v
    Pipeline D  Pipeline E  Pipeline F          (weight: 3 / 2 / 1)
    (percat,    (per-ref     (prompt-v2:
     samples=3)  dispatch)   anti-pose +
                             minor-defect,
                             samples=3)
        |         |         |
        +---------+---------+
                  |
                  v
   scripts/ensemble_jsonls.py
   --- weighted union of per-pipeline JSONLs
   --- per-category MEAN across union
   --- zero out 'spillage' (rarity prior)
   --- top-2 mean + confidence shrink
   --- rank-blend with top1_mean at w=0.22
                  |
                  v
   prediction_OTS_sub04.csv -> .zip -> Codabench
```

No weights are modified, no neural component is trained, and no
hyperparameter is selected against the hidden test labels. All design
decisions were made on a 500-capture stratified subset of the Kaputt1
validation split (`dev500`).

## Reproduction

The canonical, byte-verified reproduction recipe lives in
[`docs/current_state.md`](docs/current_state.md). Three shell commands
reproduce `prediction_OTS_sub04.csv` exactly:

```bash
# Prereqs
export OPENROUTER_API_KEY=...
export KAPUTT2_DATA=/path/to/VAND4_Retail_track/data
uv sync --all-packages

# 1. Three Gemini inference runs (resumable JSONL caches; ~1.5h, ~$350 each)
uv run python scripts/eval_gemini.py --data "$KAPUTT2_DATA" --split test \
    --workers 250 --samples 3 --enhance --per-category \
    --cache runs/test_scores/sub01.jsonl --out runs/test_scores/sub01.csv

uv run python scripts/eval_gemini.py --data "$KAPUTT2_DATA" --split test \
    --workers 250 --samples 1 --enhance --per-category --per-ref \
    --cache runs/test_scores/sub02_per_ref.jsonl --out runs/test_scores/sub02_per_ref.csv

uv run python scripts/eval_gemini.py --data "$KAPUTT2_DATA" --split test \
    --workers 250 --samples 3 --enhance --per-category --prompt-v2 \
    --cache runs/test_scores/sub02_prompt_v2.jsonl --out runs/test_scores/sub02_prompt_v2.csv

# 2. Ensemble (instant, no API cost)
uv run python scripts/ensemble_jsonls.py \
    --jsonls runs/test_scores/sub01.jsonl \
             runs/test_scores/sub02_per_ref.jsonl \
             runs/test_scores/sub02_prompt_v2.jsonl \
    --data "$KAPUTT2_DATA" --split test \
    --weights 3 2 1 --drop-cats spillage --rank-blend 0.22 \
    --out runs/test_scores/prediction_OTS_sub04.csv

# 3. Package + upload
uv run submit-retail package runs/test_scores/prediction_OTS_sub04.csv
```

The submitted CSV has MD5 `ae7ac7d6bd8c8f757683c7c1a302de30`.

## Layout

```
.
├── tech_report.pdf                   ← VAND 4.0 challenge report (8 pages)
├── docs/current_state.md             ← canonical reproduction doc
├── methods/src/methods/gemini/       ← preprocessing, prompts, OpenRouter client
├── scripts/eval_gemini.py            ← inference driver (resumable JSONL cache)
├── scripts/ensemble_jsonls.py        ← weighted union + rank-blend
├── runs/test_scores/                 ← three pipeline JSONLs + prediction_OTS_sub04.csv
├── runs/val_scores/                  ← dev500 verification JSONLs (expD/E/F)
├── tracks/retail/, utils/            ← official VAND 4.0 submission helpers (upstream)
├── pyproject.toml, uv.lock           ← uv workspace
└── LICENSE                           ← Apache-2.0
```

## OTS-VLM compliance

- **Model:** `google/gemini-3.1-pro-preview`, queried via OpenRouter's
  chat-completion endpoint. No fine-tuning, no LoRA, no adapters.
- **No training:** no neural component is trained at any point; the
  aggregator and ensembler are deterministic numerical recipes.
- **No use of test labels:** per-capture test labels are hidden from
  participants; the only test-side signal observed is the scalar
  Codabench score returned for each of the four submissions, and no
  hyperparameter was selected by optimizing it.
- **Validation use limited to dev500:** only a 500-capture stratified
  subset of the Kaputt1 validation split is used, and only to verify
  pipeline sanity, center the rank-blend plateau, and pick integer pool
  weights from a small grid. The full Kaputt1 validation split is never
  used; the Kaputt1 train split is never touched.

See `tech_report.pdf` §2.6 and §4.4 for the full eligibility argument.
