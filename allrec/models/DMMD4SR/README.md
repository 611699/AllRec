# DMMD4SR

AllRec adaptation of **DMMD4SR: Diffusion Model-based Multi-level Multimodal
Denoising for Sequential Recommendation** (ACM Multimedia 2025).

Official repository: <https://github.com/luweihai/DMMD4SR>

Source snapshot audited for this adapter: `f5e00a3ad6cb3325f5e727597fc1f80bf4c4bf2d`.

The adapter keeps only DMMD4SR-private components in this directory:

- domain-shift text/image diffusion denoising;
- ID/intent-conditioned interest-agnostic diffusion denoising;
- uncertainty prediction and sparse Top-K multimodal expert routing;
- final sequence diffusion and the released auxiliary objectives.

The released train/inference split is retained: during training the
recommendation loss uses the ID-SASRec path and the denoising modules learn
from their diffusion/KL objectives; during inference the final denoised
representation is residually injected with `denoise_weight`.

All public experiment infrastructure is inherited from AllRec: Amazon Reviews
2014 processing, leave-one-out splitting, slide-window examples, shared
Sentence-T5/SigLIP features, optimizer and scheduler, Trainer, Pipeline,
checkpointing, and evaluation metrics. No AllRec scaffold file is modified.

Compared with the released code, the adapter makes four portability/correctness
fixes: diffusion coefficients are registered buffers, devices are inferred from
runtime tensors, intent clustering supports batches smaller than the cluster
count, and inference actually consumes the second-stage conditioned denoising
outputs instead of discarding them.

Run with:

```bash
CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" accelerate launch \
  --num_processes="${NUM_PROCESSES}" \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=DMMD4SR \
  --dataset=AmazonReviews2014 \
  --category=Sports_and_Outdoors \
  --tokenizer_datasets_mode=slide_window \
  --lr=0.0003 \
  --log_dir="DMMD4SR"
```
