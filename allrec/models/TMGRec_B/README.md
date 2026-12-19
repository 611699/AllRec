# TMGRec-B

TMGRec-B is a semantic-ID sequence recommender with query-based context
condensation. This directory contains its model, tokenizer, training support,
configuration, and residual quantizer for use within AllRec.

## Architecture

Frozen item-text features pass through a shared residual MLP. The encoder models
complete history in its first N-1 layers. Its final layer uses the last valid
history state as its only query, with the full history providing keys and values.
Relative position bias uses the query's actual history position. Residual paths,
feed-forward transformations, final normalization, and padding masks are retained.

The decoder receives one raw condensed state with shape `[B,1,D]`. Its prompt is
`recent-item SID + BOS`; supervision covers target-item SID tokens only. The same
condensed state provides the contrastive query and optional text-reranking query.
Full-shape dropout masks preserve the random sampling order in the condensed layer.

## Training and evaluation

Training combines target-SID cross-entropy with full-catalog item-text contrastive
loss. The default SID loss averages token positions; contrastive temperature is
0.03 and its loss weight is 1.0. Generation gradients remain connected to the
encoder. Validation and test use separately configured beam widths, both 10 by
default. Optional text reranking uses normalized query and candidate projections.

The default encoder and decoder each have three layers, hidden width 128,
feed-forward width 512, six attention heads, and dropout 0.1. Semantic IDs use
residual KMeans; when `use_collision_bit` is enabled, the last SID position stores
a collision identifier. Training examples use sliding history windows.

## Integration

Select `TMGRec_B` with the AllRec model option. Model-specific support classes
are local to this directory; generic datasets, evaluation, logging, and other
host-framework services are imported from AllRec. Configure dataset and output
locations through the host framework. No datasets or trained weights are bundled.

With `--checkpoint`, the local pipeline checks the path and strictly loads the
model state dictionary, then runs test evaluation without training or validation.
Without a checkpoint, the host framework's training flow is retained.

`config.yaml` documents model options. Preprocessing caches are runtime artifacts;
keep them private and obtain input features through authorized dataset providers.
Experiment tracking is disabled by default and may be explicitly enabled by users.

## Privacy

See [PRIVACY.md](PRIVACY.md) for runtime-output handling, credentials, and source
publication scope. The source distribution contains no datasets, generated artifacts, credentials,
or personal author contact information.
