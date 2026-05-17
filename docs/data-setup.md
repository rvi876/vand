# Kaputt2 Data Setup (RunPod)

Reference doc for the on-pod data layout, parquets, and tarball extraction.

## Pod paths

- **Data root**: `/workspace/kaputt/`
- **Repo root**: `/workspace/kaputt-ots/` (this repo, cloned from GitHub)
- Eval entry point: `cd /workspace/kaputt-ots && uv run python scripts/eval_subspace_ad.py --data /workspace/kaputt`

## Directory layout under `/workspace/kaputt/`

```
/workspace/kaputt/
├── data/
│   ├── train/
│   │   ├── query-data/{crop, image, mask}/
│   │   └── reference-data/{image, crop}/        # crop ships in reference-crop.tar.gz
│   ├── validation/
│   │   ├── query-data/{crop, image, mask}/
│   │   └── reference-data/{image, crop}/
│   └── test/
│       ├── query-data/{crop, image, mask}/
│       └── reference-data/{image, crop}/
├── query-train.parquet
├── query-validation.parquet
├── query-test.parquet
├── reference-train.parquet
├── reference-validation.parquet
├── reference-test.parquet
├── query-crop.tar.gz                            # already extracted into data/
├── reference-crop.tar.gz                        # extract to fill reference-data/crop/
└── tarballs/                                    # original downloads
```

Each split mirrors the same skeleton — train / validation / test only differ in row count.

### What each folder holds

| Folder | Contents |
|--------|----------|
| `query-data/image/` | Full scene shots — the object is somewhere inside, often against a shelf/scene background. |
| `query-data/crop/` | Tight bounding-box crop of the object in the query image. **This is what SubspaceAD consumes.** |
| `query-data/mask/` | Binary segmentation mask of the object inside the crop. Not used in Phase 1; Phase 2 saliency masking. |
| `reference-data/image/` | Catalog-style normal photos of the same SKU. Usually object-centric on clean background. |
| `reference-data/crop/` | Tight crops of the reference object — patch-aligned with query crops. **Required for SubspaceAD.** |

## Parquet schema

`query-{split}.parquet` rows contain at least:

| Column | Description |
|--------|-------------|
| `capture_id` | Unique sample id — keys for joining predictions to GT |
| `query_image` | Path (relative to data root) to full query image |
| `query_crop` | Path to query crop |
| `query_mask` | Path to query mask |
| `reference_image` | Path to a reference full image |
| `reference_crop` | Path to a reference crop |
| `defect` | 0/1 — any defect present |
| `major_defect` | 0/1 — major defect present (subset of `defect`) |

Multiple reference rows per `capture_id` are joined separately from `reference-{split}.parquet` (the dataloader picks up to `max_references=3` per query).

## Download workflow (aria2)

Tarballs come pre-staged in `/workspace/kaputt/tarballs/` on most pods, but if you need to (re)fetch:

```bash
# Single file with 4 parallel segments
aria2c -c -x 4 -s 4 -d /workspace/kaputt -o reference-crop.tar.gz "<URL>"

# Resume an interrupted download: -c plus the same -o keeps continuity with the
# existing `.aria2` control file
```

A `reference-crop.tar.gz.aria2` control file means the download is still in
progress (or was interrupted) — it gets deleted only on clean completion.

## Extraction workflow

Always peek at the archive's path prefix first so you know whether the `-C`
target should be `/workspace/kaputt` or `/workspace/kaputt/data`:

```bash
tar -tzf /workspace/kaputt/reference-crop.tar.gz | head -5
```

Then extract with `--skip-old-files` so existing data is never overwritten:

```bash
# Prefix is `data/train/reference-data/crop/...`
tar -xzf /workspace/kaputt/reference-crop.tar.gz -C /workspace/kaputt --skip-old-files

# Prefix is `train/reference-data/crop/...`
tar -xzf /workspace/kaputt/reference-crop.tar.gz -C /workspace/kaputt/data --skip-old-files
```

Verify all three splits got crops with matching counts vs `image/`:

```bash
for split in train validation test; do
  n_img=$(ls /workspace/kaputt/data/$split/reference-data/image | wc -l)
  n_crop=$(ls /workspace/kaputt/data/$split/reference-data/crop 2>/dev/null | wc -l)
  echo "$split: image=$n_img crop=$n_crop"
done
```

## Reference masks (optional)

The `reference-{split}.parquet` files contain a `reference_mask` column whose
paths point to `data/{split}/reference-data/mask/*.png`, but **no
`reference-mask.tar.gz` is required for SubspaceAD** — the paper never uses
reference-side masks. The dataloader at
[utils/retail/dataset.py](../utils/retail/dataset.py) detects missing mask
files at load time and falls back to a zero-padded tensor, emitting a one-time
warning. Methods that genuinely need reference masks must handle that zero
fallback or be run after downloading the masks tarball.

## Notes for SubspaceAD specifically

- The method consumes `query_crop` and `reference_crop` only. Full `image` and
  `mask` are not used in Phase 1.
- Patch alignment between query and reference is the load-bearing assumption —
  crops enforce it. Don't substitute full images for crops on either side.
- `query_mask` becomes useful in Phase 2 as a saliency mask to drop background
  patches before PCA fit / patch scoring.
- Reference images on their own (without crops) are not enough for SubspaceAD
  unless they happen to already be object-centric catalog photos — in which
  case treating the full image as a crop is acceptable, but for Kaputt we ship
  proper crops in `reference-crop.tar.gz` for all splits.
