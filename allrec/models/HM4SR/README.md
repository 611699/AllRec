# HM4SR

AllRec adaptation of **Hierarchical Time-Aware Mixture of Experts for
Multi-Modal Sequential Recommendation** (WWW 2025).

The adapter keeps every HM4SR-specific component under this directory:

- `dataset.py` restores timestamps aligned with Amazon interaction sequences;
- `tokenizer.py` prepares frozen text/image embeddings, multi-hot category
  targets, timestamp windows, and one next-item target per training row;
- `model.py` implements Interactive MoE, Temporal MoE, three causal
  Transformer encoders, and CP/IDCL/PCL.

Public experiment infrastructure is intentionally inherited from AllRec:
shared text/image feature extractors, sequence length, optimizer and scheduler,
batch sizes, Pipeline, Trainer, metrics, and checkpoint/evaluation protocol.
Only HM4SR-specific modeling and auxiliary objectives live in this adapter.

Run on an AllRec Amazon Reviews 2014 category with:

```bash
python main.py --model HM4SR --dataset AmazonReviews2014 \
  --category Toys_and_Games
```

The shared AllRec text and image embedding caches are reused. HM4SR's
timestamp and tokenized-sequence caches are stored under
`<dataset cache>/processed/HM4SR/`.

The paper reports NDCG and MRR, while AllRec's shared evaluator exposes NDCG
and Recall. This adapter deliberately follows the repository-wide protocol so
HM4SR is compared under the same public setup as other AllRec models.
