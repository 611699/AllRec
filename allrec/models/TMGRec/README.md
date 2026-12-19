# TMGRec

TMGRec is a semantic-ID sequence recommender with query-based context condensation
and inference-time Collaborative Retrieval-Augmented Generation (CRAG). This
module integrates with the AllRec framework and includes local model-specific
training, tokenization, quantization, memory, and retrieval support.

## Generation and training

Frozen item-text features pass through a shared residual MLP. The first N-1
encoder layers process complete history; the final layer uses the last valid
state as one query with full-history keys and values. Relative position bias
retains the actual query position. The decoder receives the raw condensed state
`[B,1,D]` and the prompt `recent-item SID + BOS`, supervising only the target SID.
Contrastive learning and ordinary text reranking use the same condensed state.

Training combines mean target-SID cross-entropy with full-catalog item-text
contrastive loss. CRAG adds no training loss or trainable parameters. Defaults
include three encoder and decoder layers, hidden width 128, feed-forward width
512, six attention heads, dropout 0.1, contrastive temperature 0.03, and contrastive
weight 1.0. Validation and test beam widths are both 10. Semantic IDs use residual
KMeans with an optional final collision identifier.

## Collaborative memory

After restoring the trained checkpoint, build memory exclusively from training
history windows. Each record stores normalized interest h, the raw mean key
`(h+t)/2` using normalized target projection t, confidence `max(h dot t,0)`, the
last interacted item, the true target, and ten generated beam candidates.

Retrieve local records with the same recent item and global records from the full
bank. Both branches apply the same strict threshold to raw mean-key inner products
and select at most their configured K. An overlapping record remains separate
evidence in both branches. Local search is exact; global search supports Flat or
FAISS IVF with exact shortlist rescoring.

Deduplicate the current beam, retrieved true targets, and retrieved beam items to
form one candidate union. For the current interest and every retrieved interest,
compute cosine-score softmax entropy on that same union and set `E=exp(-H)`.
Rank candidates by their dot product with:

`q = E_u*h_u + sum_i(clip(relevance_ui,0,1) * confidence_i * E_i * h_i)`

Retrieval and diagnostics retain raw relevance scores; clipping applies only to
fusion. A zero fusion weight does not remove that history's candidate contribution.
Rows with no retrieval use ordinary generation/reranking. Short augmented results
are padded with item zero. Setting either retrieval K to zero disables that branch.
Detailed sample logging is disabled by default.

With `log_efficiency` enabled, the first test pass measures the TMGRec-B base
branch before memory construction. The second pass uses the same weights and
test examples and runs encoding and beam search again for TMGRec, including
retrieval and augmented reranking. Each pass has its own efficiency report.
With the switch off, the two branches share one encoder and beam search pass.
Both modes retain the Base, Memory and Lift comparison.

## Integration and runtime storage

Select `TMGRec` with the AllRec model option. The pipeline supports one process
and one GPU. Stage one uses the following order of precedence.

1. An explicit `--checkpoint` replaces the local snapshot after strict loading
   and triggers a memory rebuild.
2. Reuse the dataset's `processed/TMGRec/history_memory/model.pth` if present.
3. Only if that snapshot is missing, search `<ckpt_dir>/TMGRec_B/*.pth` for
   matching AllRec filenames. Compare the dataset, category and CLI overrides
   regardless of argument order. Ignore the run ID, filename hash, logging,
   checkpoint directory and `retrieval_*` options. Choose the most recently
   modified match, breaking ties by filename. Strictly load the weights, save
   them as the missing TMGRec snapshot and build memory without training.
   Filenames cannot establish whether YAML defaults were identical.
4. Train stage one if no matching checkpoint exists.

Only the first-stage snapshot is reused from `processed/TMGRec/history_memory/`.
Each final evaluation rebuilds the memory bank and any enabled index in RAM
from training windows. The pipeline skips disk reads and writes for memory
tensors, candidate JSON and IVF indices. `Memory Build (s)` includes the item
projection, training-window generation and index construction. Both inference
timers exclude this interval. Epoch validation uses the base generator only.

No datasets, weights, or memory artifacts are bundled. Experiment tracking is
disabled by default and may be explicitly enabled by users.

## Privacy

See [PRIVACY.md](PRIVACY.md) for runtime data, paths, credentials, optional tracking,
and the limits of a directory-scoped source release. No personal author identifiers, private contacts, credentials, or generated
artifacts are bundled here.
