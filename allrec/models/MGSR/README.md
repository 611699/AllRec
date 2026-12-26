# MGSR in AllRec

This directory adapts the authors' released implementation of
**Multimodal Generative Sequential Recommendation with Adaptive Contrastive
Learning** (Chang Sun, Long Chen, Mengyao Jiang and Bin Wu, *Information
Fusion* 136, 104556, 2026; DOI: `10.1016/j.inffus.2026.104556`).

- Paper: <https://doi.org/10.1016/j.inffus.2026.104556>
- Official code: <https://github.com/SunChang726/MGSR>
- Reference commit: `6d8c7333bf81263cc3dadcc041e9edf1b38085dc`

## Preserved MGSR logic

- dynamic text/image weighting followed by cross-modal attention;
- contrastive cross-modal alignment and two-level EMA semantic quantization;
- balanced capacity-constrained nearest-code assignment that makes every item
  SID pair unique without adding a non-MGSR collision-token level;
- Transformer sequence encoding with position and time-interval embeddings;
- behavior-profile-conditioned temperatures and curriculum hard-negative mining;
- coarse semantic generation, within-coarse fine generation, and the released
  diversity/novelty-aware final ranking stage;
- Adam with adaptive learning-rate decay. Shared values such as learning rate,
  weight decay, epoch count, patience, sequence length and evaluation settings
  inherit the defaults in `allrec/common.yaml`.

The released retrieval code uses separate coarse/fine embeddings only during
inference, so those tensors never receive gradients. It also truncates each
coarse bucket before applying the trained fine generator even though all items
in that bucket have the same coarse score. That makes validation rankings
largely independent of the decreasing training loss. The AllRec adapter fixes
both issues: ranking representations reuse the trained generator classifier
weights, and per-coarse candidates are selected by the trained conditional fine
score before the final diversity/novelty reranking.
Checkpoints created before the ranking fix remain structurally loadable; their
two untrained legacy ranking tensors are discarded. A checkpoint trained with
the previous 200-step history setting is migrated by retaining its first 20
position embeddings. Checkpoints trained with old collided SIDs are rejected,
because their learned code embeddings and generators no longer have the same
meaning and must not be silently mixed with the rebuilt catalog.

The sequential user/item hidden size is set to 128 with a 256-dimensional FFN.
This replaces the released code's 768-dimensional hidden state and 3072-dimensional
FFN to avoid a prohibitively large coarse-conditioned fine-generation tensor.
The maximum history length is not overridden by MGSR and is therefore 20 under
the current AllRec common configuration.

Amazon Reviews 2014 exposes text and image information, so the adapter uses
those two real modalities and does not create fake audio features. The normal
AllRec chronological leave-one-out split is retained. A model-local dataset
adapter restores the raw interaction timestamps required by MGSR without
changing the shared dataset scaffold.

The official repository contains the core modules but no complete dataset
loader or runnable experiment entry point. Its top-level model also makes
full-catalog cross-modal alignment quadratic in the number of items. This
adapter trains the paper's semantic-ID tokenizer on item mini-batches, freezes
the resulting IDs, and then trains the sequential recommendation objective.
This is the stage separation implied by the paper's tokenization / user-model /
inference pipeline and makes the implementation runnable on Amazon catalogs.

## Cache layout

MGSR reads shared text and image embeddings from `<dataset cache>/processed/`. Its mapping checks cover MGSR artifacts only. Model-specific files live under

```text
<dataset cache>/processed/MGSR/
```

There is no cache version directory, config hash, or hash-named subdirectory.
Feature extractor names, the semantic assignment method and other material
semantic-tokenizer settings are written into readable filenames. The two-level
semantic IDs are JSON keyed by the dataset's raw item IDs. Tokenized split
directory names contain their mode, sequence length, item count, and split; a
readable mapping JSON guards against silently loading a stale numeric item
mapping.

## Run

```bash
accelerate launch main.py --model=MGSR --category=Beauty
```

The first run extracts text/image embeddings and trains the semantic tokenizer.
For a preprocessing smoke test, its cost can be reduced explicitly, for example
with `--semantic_tokenizer_epochs=1`; this changes the readable semantic-ID
cache filename and does not overwrite the paper-default assignment.
