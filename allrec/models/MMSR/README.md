# MMSR adapter

This directory adapts the CIKM 2023 model **Adaptive Multi-Modalities
Fusion in Sequential Recommendation Systems** to AllRec. The reference
implementation calls the model `VLGraph`:

- paper: <https://doi.org/10.1145/3583780.3614775>
- released code: <https://github.com/HoldenHu/MMSR>

The adapter preserves the model-specific path:

1. Load AllRec's shared item-level text and image embeddings.
2. Train the released linear autoencoder independently per modality, reduce
   the shared features to the MMSR hidden dimension, and run
   `MiniBatchKMeans` over available modality features.
3. Initialize independently trainable modality-code embeddings from the
   cluster-center representations and connect each item to its nearest `k`
   codes.
4. Build one modality-enriched sequence graph per user. Relation ids and
   directions match the released graph builder.
5. Add node-type and mean positional embeddings.
6. Apply homogeneous content attention and heterogeneous type-specific QKV
   attention independently. Q/K/V stay independent; this intentionally fixes
   the released implementation's accidental Q-to-K/V overwrite.
7. Compute the non-invasive `hohe` and `heho` paths, jointly select between
   them with a node-level update gate, and fuse the paper's global attention.
8. Last-pool the final item node and score the complete item catalog with
   cross entropy.

Only the public feature source is changed: the original ResNet-50/T5 extraction
is replaced by the common AllRec feature cache, while MMSR's AE and clustering
remain model-specific. Dataset splitting, training,
checkpointing, and evaluation remain AllRec-native. MMSR-specific clustering
artifacts are stored below the dataset's `processed/MMSR` directory; the
shared text/image embedding files are neither copied nor overwritten.

Run with, for example:

```bash
python main.py --model MMSR --dataset AmazonReviews2014 \
  --category Beauty
```
