import os
import time
from logging import getLogger

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from allrec.efficiency import get_monitor
from allrec.trainer import Trainer
from allrec.utils import Colors


class OMG_Trainer(Trainer):
    """OMG trainer with SFT plus an optional RL continuation stage."""

    def __init__(self, config: dict, model, tokenizer):
        super().__init__(config, model, tokenizer)
        self.logger = getLogger()
        self.tokenizer = tokenizer
        checkpoint_root = os.path.splitext(self.saved_model_ckpt)[0]
        self.saved_model_ckpt = os.path.join(checkpoint_root, "sft", "best.pth")
        self.sft_checkpoint_path = self.saved_model_ckpt
        self.rl_best_checkpoint_path = os.path.join(checkpoint_root, "rl", "best.pth")
        if config["train_stage"] in {"sft", "sft_rl"}:
            os.makedirs(os.path.dirname(self.sft_checkpoint_path), exist_ok=True)
        self._policy_model_is_prepared = False
        self.reference_policy = None

    def fit(self, train_dataloader, val_dataloader):
        training_result = super().fit(train_dataloader, val_dataloader)
        self._policy_model_is_prepared = True
        return training_result

    def load_checkpoint(self, checkpoint_path: str) -> None:
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        unwrapped_model.load_state_dict(state_dict)
        self.log(f"[OMG] Loaded checkpoint: {checkpoint_path}")

    def build_reference_policy(self):
        policy_model = self.accelerator.unwrap_model(self.model)
        reference_policy = type(policy_model)(
            self.config,
            policy_model.dataset,
            self.tokenizer,
        )
        reference_policy.load_state_dict(policy_model.state_dict())
        reference_policy.to(self.config["device"])
        reference_policy.eval()
        for param in reference_policy.parameters():
            param.requires_grad_(False)
        self.reference_policy = reference_policy
        return reference_policy

    @staticmethod
    def _selective_log_softmax(
        logits: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)

    def _extract_target_item_ids(self, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.to(self.accelerator.device)
        if labels.ndim == 1:
            return labels
        valid_mask = labels != self.tokenizer.ignored_label
        if not valid_mask.any(dim=1).all():
            raise ValueError("OMG RL received a sample without a valid target label.")
        label_positions = torch.arange(
            labels.shape[1],
            device=labels.device,
        ).unsqueeze(0)
        last_valid_positions = torch.where(
            valid_mask,
            label_positions,
            torch.zeros_like(label_positions),
        ).max(dim=1).values
        return labels.gather(
            dim=1,
            index=last_valid_positions.unsqueeze(1),
        ).squeeze(1)

    def _compute_generated_token_log_probs(
        self,
        model,
        input_ids: torch.Tensor,
        generated_token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        logits = model(
            {
                "input_ids": input_ids,
                "output_ids": generated_token_ids,
                "attention_mask": attention_mask,
                "seq_lens": seq_lens,
            },
            mode="rl_logits",
        )
        logits = logits[:, :-1, :]
        target_token_ids = generated_token_ids[:, 1:]
        return self._selective_log_softmax(logits, target_token_ids)

    def _gather_reward_matrix(self, local_reward_matrix: torch.Tensor):
        local_rows = torch.tensor(
            [local_reward_matrix.shape[0]],
            device=local_reward_matrix.device,
        )
        if self.accelerator.num_processes == 1:
            return local_reward_matrix, 0, local_reward_matrix.shape[0]

        row_counts = self.accelerator.gather(local_rows).long()
        max_rows = int(row_counts.max().item())
        if local_reward_matrix.shape[0] < max_rows:
            padding = local_reward_matrix.new_zeros(
                max_rows - local_reward_matrix.shape[0],
                local_reward_matrix.shape[1],
            )
            local_reward_matrix = torch.cat(
                [local_reward_matrix, padding],
                dim=0,
            )

        gathered_reward_matrix = self.accelerator.gather(local_reward_matrix)
        gathered_reward_matrix = gathered_reward_matrix.view(
            self.accelerator.num_processes,
            max_rows,
            -1,
        )
        row_ids = torch.arange(
            max_rows,
            device=local_reward_matrix.device,
        ).unsqueeze(0)
        valid_mask = row_ids < row_counts.unsqueeze(1)
        gathered_reward_matrix = gathered_reward_matrix[valid_mask]

        local_start = int(
            row_counts[: self.accelerator.process_index].sum().item()
        )
        local_end = local_start + int(
            row_counts[self.accelerator.process_index].item()
        )
        return gathered_reward_matrix, local_start, local_end

    def _prepare_rl_batch(self, batch: dict) -> dict:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        seq_lens = batch["seq_lens"]
        target_item_ids = self._extract_target_item_ids(batch["labels"])
        reward_function_names = [
            getattr(reward_function, "__name__", "")
            for reward_function in self.rl_reward_functions
        ]
        needs_entropy_reward = (
            "entropy_reward_function" in reward_function_names
        )
        needs_similarity_scores = any(
            name != "entropy_reward_function"
            for name in reward_function_names
        )
        return_full_item_scores = bool(
            self.config.get("rl_full_item_scores", False)
        )

        policy_model = self.accelerator.unwrap_model(self.model)
        with torch.no_grad():
            (
                generated_token_ids,
                similarity_scores,
                encoder_item_logits,
            ) = policy_model.generate(
                batch,
                n_return_sequences=self.rl_num_generations,
                return_intermediate_outputs=True,
                return_similarity_scores=needs_similarity_scores,
                return_encoder_item_logits=needs_entropy_reward,
                return_full_item_scores=return_full_item_scores,
                target_item_ids=(
                    target_item_ids
                    if needs_similarity_scores and not return_full_item_scores
                    else None
                ),
            )
            reference_token_log_probs = self._compute_generated_token_log_probs(
                self.reference_policy,
                input_ids=input_ids,
                generated_token_ids=generated_token_ids,
                attention_mask=attention_mask,
                seq_lens=seq_lens,
            )

        repeated_target_item_ids = torch.repeat_interleave(
            target_item_ids,
            self.rl_num_generations,
            dim=0,
        )
        reward_dtype_reference = (
            similarity_scores
            if similarity_scores is not None
            else encoder_item_logits
        )
        local_reward_matrix = torch.zeros(
            generated_token_ids.shape[0],
            len(self.rl_reward_functions),
            device=input_ids.device,
            dtype=reward_dtype_reference.dtype,
        )
        for function_index, reward_function in enumerate(
            self.rl_reward_functions
        ):
            if (
                getattr(reward_function, "__name__", "")
                == "entropy_reward_function"
            ):
                reward_values = reward_function(
                    generated_token_ids,
                    encoder_item_logits,
                )
                reward_values = torch.repeat_interleave(
                    reward_values,
                    self.rl_num_generations,
                    dim=0,
                )
            else:
                reward_values = reward_function(
                    similarity_scores,
                    repeated_target_item_ids,
                )
                if reward_values.ndim > 1:
                    reward_values = reward_values[:, -1]
            local_reward_matrix[:, function_index] = reward_values

        (
            global_reward_matrix,
            local_reward_start,
            local_reward_end,
        ) = self._gather_reward_matrix(local_reward_matrix)
        global_rewards = (
            global_reward_matrix
            * self.rl_reward_weights.to(
                input_ids.device,
                dtype=global_reward_matrix.dtype,
            ).unsqueeze(0)
        ).sum(dim=1)
        if global_rewards.numel() % self.rl_num_generations != 0:
            raise ValueError(
                "OMG gathered RL rewards must be divisible by rl_num_generations. "
                f"Got {global_rewards.numel()} rewards and "
                f"rl_num_generations={self.rl_num_generations}."
            )
        grouped_rewards = global_rewards.view(-1, self.rl_num_generations)
        grouped_reward_means = grouped_rewards.mean(dim=1).repeat_interleave(
            self.rl_num_generations
        )
        grouped_reward_stds = grouped_rewards.std(dim=1).repeat_interleave(
            self.rl_num_generations
        )
        global_advantages = (
            global_rewards - grouped_reward_means
        ) / (grouped_reward_stds + 1e-4)
        local_advantages = global_advantages[
            local_reward_start:local_reward_end
        ]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "seq_lens": seq_lens,
            "generated_token_ids": generated_token_ids,
            "reference_token_log_probs": reference_token_log_probs,
            "advantages": local_advantages,
            "mean_reward": global_rewards.mean().detach(),
        }

    def compute_rl_loss(self, rl_batch: dict) -> torch.Tensor:
        policy_token_log_probs = self._compute_generated_token_log_probs(
            self.model,
            input_ids=rl_batch["input_ids"],
            generated_token_ids=rl_batch["generated_token_ids"],
            attention_mask=rl_batch["attention_mask"],
            seq_lens=rl_batch["seq_lens"],
        )
        reference_token_log_probs = rl_batch["reference_token_log_probs"]
        advantages = rl_batch["advantages"].detach()
        log_prob_difference = (
            reference_token_log_probs - policy_token_log_probs
        )
        per_token_kl = torch.exp(log_prob_difference) - (
            log_prob_difference
        ) - 1

        policy_ratio = torch.exp(
            policy_token_log_probs - policy_token_log_probs.detach()
        )
        per_token_loss = -(
            policy_ratio * advantages.unsqueeze(1)
            - self.rl_kl_beta * per_token_kl
        )

        if self.config.get("rl_dapo", False):
            return per_token_loss.sum() / per_token_loss.numel()
        if self.config.get("rl_gspo", False):
            sequence_score = torch.exp(
                (
                    policy_token_log_probs
                    - policy_token_log_probs.detach()
                ).mean(dim=1)
            )
            sequence_kl = per_token_kl.mean(dim=1)
            return -(
                sequence_score * advantages
                - self.rl_kl_beta * sequence_kl
            ).mean()
        return per_token_loss.mean(dim=1).mean()

    def fit_rl(self, train_dataloader, val_dataloader):
        os.makedirs(os.path.dirname(self.rl_best_checkpoint_path), exist_ok=True)
        if self.reference_policy is None:
            self.build_reference_policy()

        policy_model = self.accelerator.unwrap_model(self.model)
        self.rl_reward_functions = policy_model.rl_reward_functions
        configured_reward_weights = policy_model.rl_reward_weights
        if configured_reward_weights is None:
            self.rl_reward_weights = torch.ones(
                len(self.rl_reward_functions),
                dtype=torch.float32,
            )
        else:
            if len(configured_reward_weights) != len(
                self.rl_reward_functions
            ):
                raise ValueError(
                    "OMG rl_reward_weights length must match the number "
                    "of reward functions."
                )
            self.rl_reward_weights = torch.tensor(
                configured_reward_weights,
                dtype=torch.float32,
            )

        self.rl_num_generations = int(
            self.config.get("rl_num_generations", 1)
        )
        if self.rl_num_generations < 2:
            raise ValueError(
                "OMG rl_num_generations must be at least 2 for grouped "
                "reward normalization."
            )
        self.rl_kl_beta = float(self.config.get("rl_beta", 0.0))

        optimizer = AdamW(
            self.model.parameters(),
            lr=float(self.config["rl_learning_rate"]),
            weight_decay=float(self.config.get("rl_weight_decay", 0.0)),
        )

        if self._policy_model_is_prepared:
            optimizer, train_dataloader, val_dataloader = self.accelerator.prepare(
                optimizer,
                train_dataloader,
                val_dataloader,
            )
        else:
            self.model, optimizer, train_dataloader, val_dataloader = self.accelerator.prepare(
                self.model,
                optimizer,
                train_dataloader,
                val_dataloader,
            )
            self._policy_model_is_prepared = True

        rl_train_epochs = int(self.config.get("rl_train_epochs", 1))
        total_steps = len(train_dataloader) * rl_train_epochs
        if total_steps == 0:
            self.log("[OMG RL] No training steps needed.")
            return 0, -1

        rl_best_epoch = 0
        rl_best_val_score = -1
        self.log(
            f"[OMG RL] Total training steps (per device): {total_steps}, "
            f"epochs={rl_train_epochs}, "
            f"num_generations={self.rl_num_generations}"
        )

        efficiency = get_monitor(self)
        for epoch in range(rl_train_epochs):
            if efficiency:
                efficiency.stage = 'RL'
                efficiency.start("train")
            epoch_start = time.time()
            self.model.train()
            epoch_loss_sum = torch.tensor(
                0.0,
                device=self.accelerator.device,
            )
            epoch_reward_sum = torch.tensor(
                0.0,
                device=self.accelerator.device,
            )
            progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}OMG RL{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            )

            for batch in progress_bar:
                optimizer.zero_grad()
                rl_batch = self._prepare_rl_batch(batch)
                loss = self.compute_rl_loss(rl_batch)
                self.accelerator.backward(loss)

                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(),
                        self.config["max_grad_norm"],
                    )

                optimizer.step()
                epoch_loss_sum += loss.detach()
                epoch_reward_sum += rl_batch["mean_reward"].to(
                    epoch_reward_sum.device
                )

            average_loss = self.accelerator.reduce(
                epoch_loss_sum / len(train_dataloader),
                reduction="mean",
            ).item()
            average_reward = self.accelerator.reduce(
                epoch_reward_sum / len(train_dataloader),
                reduction="mean",
            ).item()
            if efficiency:
                efficiency.finish()
            self.log(
                f"[OMG RL][Epoch {epoch + 1}] Loss: {average_loss:.8f}, "
                f"Reward: {average_reward:.8f}"
                + ("" if efficiency else f", Train Time: {time.time() - epoch_start:.2f}s")
            )

            if (epoch + 1) % self.config["eval_interval"] == 0:
                eval_start = time.time()
                val_results = self.evaluate(val_dataloader, split="rl_val")
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                if self.accelerator.is_main_process:
                    self.log(
                        f"[OMG RL][Epoch {epoch + 1}] Val Results: {val_results}"
                        + ("" if efficiency else f", Val Time: {time.time() - eval_start:.2f}s")
                    )

                val_score = val_results[self.config["val_metric"]]
                if val_score > rl_best_val_score:
                    rl_best_val_score = val_score
                    rl_best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        unwrapped_model = self.accelerator.unwrap_model(self.model)
                        torch.save(
                            unwrapped_model.state_dict(),
                            self.rl_best_checkpoint_path,
                        )
                        self.log(
                            f"[OMG RL][Epoch {epoch + 1}] Saved RL checkpoint "
                            f"to {self.rl_best_checkpoint_path}"
                        )

                if (
                    self.config["patience"] is not None
                    and epoch + 1 - rl_best_epoch
                    >= self.config["patience"]
                ):
                    self.log(f"[OMG RL] Early stopping at epoch {epoch + 1}")
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)

        self.log(
            f"[OMG RL] Best epoch: {rl_best_epoch}, "
            f"Best val score: {rl_best_val_score}"
        )
        if efficiency:
            efficiency.best_epoch = rl_best_epoch
        return rl_best_epoch, rl_best_val_score
