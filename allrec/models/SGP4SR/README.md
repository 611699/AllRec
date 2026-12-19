# SGP4SR in AllRec

This directory adapts the official AAAI 2026 implementation of
**SGP4SR: Separated-Modality Guided User Preference Learning for Multimodal
Sequential Recommendation** into AllRec.

- Paper: <https://ojs.aaai.org/index.php/AAAI/article/view/38528>
- Official code: <https://github.com/changhongli1/SGP4SR>
- Audited source commit: `62e894afd23c171a4d43c5a5b2162e57b96baa5c`

## Boundary between public and private code

AllRec provides dataset loading, leave-one-out splitting, sequence tokenization,
shared image/text feature extraction and caching, training, distributed execution,
checkpointing, and ranking evaluation. This model directory contains only the
SGP4SR-specific CGC graph construction, CIP clustering, ICA updates, modality
branches, losses, and prediction fusion. No AllRec scaffold file is modified.

The official repository calls a customized RecBole `data_preparation` that is not
included in its release and imports a missing `data.transform` module. Here the
required co-occurrence graph is reconstructed from AllRec's training-only
sequence prefix (excluding validation/test targets). The official dense matrices
are represented sparsely, and cosine top-k search is computed in blocks.

For real items with non-tied neighbor scores, the sparse graph construction has
been checked against the released dense equations. This adaptation deliberately
does not reproduce three release-code artifacts: padding is excluded from graphs
and clustering, the final real item is retained during clustering, and missing
zero-score co-occurrence neighbors are not filled with arbitrary item ids. These
choices follow the paper's real-item graph definition and AllRec's padding
contract rather than reproducing source-code bugs.

## Run

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes=1 \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=SGP4SR \
  --dataset=AmazonReviews2014 \
  --category=Baby
```

AllRec's configured public image/text extractors are used by default. Consequently,
the resulting metrics are not directly comparable with runs that use the paper's
precomputed 4096-dimensional image features and 384-dimensional text features;
changing extractor names alone does not recreate those exact feature files. The
paper uses 50 CIP centers for Pantry/Baby and 60 for Clothing/Office; pass
`--means_k=60` for the latter two.

The public training/evaluation protocol also remains AllRec-owned. The default
configuration keeps batch size 512 and reports Recall/NDCG at 10 and 50. The
released repository instead sets batch size 256, reports at 5/10/20/50, and
selects checkpoints with Recall@5. In addition, the model excludes padding from
the cross-entropy candidate set, while the released code includes item id 0 in
that denominator. These are intentional framework-boundary differences, not
bit-for-bit reproduction claims.

The released Gumbel-softmax assignment is stochastic in both training and
evaluation, and this adaptation retains that behavior.

Model-private graph and cluster artifacts are cached under
`<dataset cache>/processed/SGP4SR/`. Shared modality embeddings remain in the
canonical AllRec dataset cache and are reusable by other models.
