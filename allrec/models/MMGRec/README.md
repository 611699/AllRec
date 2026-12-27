# MMGRec in AllRec

This directory adapts the official implementation of **MMGRec: Multimodal
Generative Recommendation with Transformer Model**
([paper](https://arxiv.org/abs/2404.16555),
[official code](https://github.com/hanliu95/MMGRec), reference commit
`33b5d1a69f0bcd091343d8281e98a60224c7d854`).

The adapter keeps the paper's main components:

- image/text feature fusion plus collaborative embeddings;
- two-layer mean GraphSAGE trained with BPR;
- a three-stage Graph RQ-VAE and a fourth popularity token;
- a relation-aware Transformer encoder and standard autoregressive decoder;
- fixed-length beam search with valid Rec-ID prefix constraints by default,
  following the paper's inference section (§4.4).

Private architecture defaults follow the released scripts: 64-dimensional
GraphSAGE/Transformer representations, four 64-dimensional attention heads,
and a 64-dimensional FFN. GraphSAGE/RQ-VAE have their own pretraining settings;
these do not override the public recommender training parameters.

Generator and RQ-VAE initialization also follow the released scripts: Linear
layers retain PyTorch's default weights/biases, and the generator's trainable
Rec-ID embeddings use the default normal initialization (except AllRec's zero
padding row). RQ codebooks are created and initialized one level at a time with
uniform values in `[-1 / codebook_size, 1 / codebook_size]`. No global Xavier
pass overwrites these defaults or the frozen graph representations. RQ-VAE
initial weights match the official class exactly for the same seed; the
generator matches initialization policies, not the upstream script's random
draw order for its differently organized modules.

Two inconsistencies in the released scripts are resolved using the paper's
method definition: Eq. (4)'s trainable item CF embedding is retained even
though `tgt_input.py` omits it, and a generator input never includes the target
interaction or its future even though `src_input.py` reuses a user-level
matrix containing that target (the `mmgrec_set` mode instead excludes
only the target interaction, as in the paper). The released script also runs
only one generator epoch despite
declaring `epoch_max = 1000`. This adapter deliberately inherits shared
optimization, sequence-length, training, and evaluation settings from
`allrec/common.yaml`, while overriding only the dataset construction mode to
`mmgrec_set` so the default training instances retain MMGRec's method definition.
The recommender delegates to AllRec's shared Trainer: AdamW, cosine scheduling
with warmup, clipping, validation, checkpointing, and early stopping. The old
dedicated constant-learning-rate SGD trainer and its momentum option are no
longer used. Other public values are not duplicated in MMGRec's config.

AllRec-specific protocol:

- the shared Amazon dataset and its chronological leave-one-out split are used;
- only `train = sequence[:-2]` interactions enter GraphSAGE and popularity;
- validation/test targets never enter the graph or popularity calculation;
- `tokenizer_datasets_mode` defaults to `mmgrec_set`: every training interaction
  is used once as the target and removed from that user's remaining training
  interaction set; long histories are sampled deterministically;
- explicit `slide_window` trains on chronological prefixes and truncates to the
  latest `max_item_seq_len` history items; validation/test use tail windows;
- `compression` uses the shared tokenizer's packed next-item labels. During
  forward, each supervised position is expanded into its own causal history
  prefix before the bidirectional encoder runs. This preserves all targets
  without exposing later items. It can require more memory than slide_window
  at the same configured batch size (up to `max_item_seq_len` targets per row);
- `mmgrec_set` is the paper-oriented default; `slide_window` and `compression`
  remain available as AllRec sequential next-item comparison modes;
- `user_ids` are retained in every mode for relation-aware attention;
- Amazon uses the two available modalities, text and image (no fake audio
  vectors are introduced).

Preprocessing artifacts are isolated directly under
`<dataset cache>/processed/MMGRec/`. Feature extractors and all material GraphSAGE/RQ-VAE settings are encoded in
readable filenames. Rec-IDs are stored as JSON; graph representations use a
PyTorch tensor file. The leave-one-out splits live under
`tokenized_datasets/<settings>/<split>/`. The settings include the item mapping
and interaction hashes. Existing model caches are not modified.
Preprocessing RNGs (Python, NumPy, PyTorch CPU/CUDA) are isolated and restored,
so creating or reusing these artifacts cannot change generator initialization.
Feature extraction is isolated as well. Version-5 names distinguish the new
RQ-VAE initialization from previous artifacts, and tokenized split names include the
data mode. Old artifacts are not deleted. Existing 128-dimensional generator
checkpoints are not compatible with the new 64-dimensional default model.
Existing public text/image features are still reused; only MMGRec's private
preprocessing is regenerated. Retrain the generator to evaluate the new
initialization rather than loading old learned weights.

Run with the ordinary AllRec entry point, for example:

```bash
accelerate launch main.py --model=MMGRec \
  --dataset=AmazonReviews2014 --category=Toys_and_Games
```

The first run extracts/loads the existing AllRec text and image embeddings,
then trains GraphSAGE and RQ-VAE. Their epoch counts can be overridden with
`--graph_pretrain_epochs` and `--rqvae_pretrain_epochs`.

`constrained_generation` defaults to `true`. The old public scripts omit
constraints, unlike the paper's v4 inference description. To compare with
that older decoding behavior, explicitly set it to `false`. An invalid
generated four-token tuple is mapped to item ID `0`, rather than being repaired
in that mode, so invalid tuples can consume recommendation slots.
