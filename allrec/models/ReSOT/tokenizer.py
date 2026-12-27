from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from allrec.tokenizer import AbstractTokenizer
from .rqvae.quantizer import quantize


class FiveTasks(Dataset):
    """三个序列任务复用同一份滑窗，两个物品翻译任务覆盖整个目标类别。"""
    def __init__(self, windows, tokens, prompts, max_length):
        self.windows = windows
        self.tokens = tokens
        self.prompts = prompts
        self.max_length = max_length

    def __len__(self):
        return 3 * len(self.windows) + 2 * (self.tokens.size(1) - 1)

    def __getitem__(self, index):
        if index < 3 * len(self.windows):
            task, row = divmod(index, len(self.windows))
            sample = self.windows[row]
            length = int(sample["seq_lens"])
            history = sample["input_ids"][:length]
            target = sample["labels"][length - 1]
            if task < 2:  # seqrec / seqimage
                src = dst = task
                prompt = self.prompts[0, :0]
            else:  # fusionseqrec
                src = random.randrange(2)
                dst = 1 - src
                prompt = self.prompts[2]
        else:  # item2image / image2item
            src, row = divmod(index - 3 * len(self.windows), self.tokens.size(1) - 1)
            dst = 1 - src
            target = row + 1
            history = [target]
            prompt = self.prompts[src]
        ids = torch.zeros(self.max_length, dtype=torch.long)
        context = torch.cat((prompt, self.tokens[src, history].flatten()))
        ids[:len(context)] = context
        ids[len(context)] = 1
        labels = torch.cat((self.tokens[dst, target], torch.ones(1, dtype=torch.long)))
        return {"input_ids": ids, "attention_mask": ids.ne(0), "labels": labels}


class ReSOT_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["modality"] != "multimodal" or config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("ReSOT 需要 modality=multimodal 和 tokenizer_datasets_mode=slide_window。")
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]
        self.user2id = dataset.user2id
        self.n_digit = config["n_codebook"]
        self.size = config["codebook_size"]
        if self.n_digit < 2:
            raise ValueError("ReSOT 使用末两层消除冲突，至少需要两个码本。")
        self.codes = torch.stack([self._codes("text"), self._codes("image")])
        # 0 为 PAD 和解码起点，1 为 EOS。模态、层、软提示各自占独立区间。
        offsets = torch.arange(2 * self.n_digit).view(2, 1, -1) * self.size + 2
        self.tokens = torch.zeros(2, dataset.n_items, self.n_digit, dtype=torch.long)
        self.tokens[:, 1:] = self.codes + offsets
        start = 2 + 2 * self.n_digit * self.size
        self.vocab_size = start + 3 * config["prompt_num"]
        self.prompts = torch.arange(start, self.vocab_size).view(3, config["prompt_num"])

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def _codes(self, modality):
        folder = Path(self.dataset.processed_dir) / "ReSOT"
        folder.mkdir(parents=True, exist_ok=True)
        name = self.config[f"{modality}_feature_extractor"].replace("/", "-")
        base = folder / f"{name}_{modality}_{self.n_digit}_{self.size}"
        path = folder / (base.name + ".npy")
        if path.exists():
            codes = np.load(path, allow_pickle=False)
            if codes.shape == (self.dataset.n_items - 1, self.n_digit):
                self.log(f"[ReSOT] Loaded {path}")
                return torch.from_numpy(codes)
        extract = self._encode_text_embs if modality == "text" else self._encode_img_embs
        features = extract(self.dataset, self.dataset.processed_dir)
        codes = quantize(features, self.config, base, self.log)
        np.save(path, codes)
        return torch.from_numpy(codes)

    def tokenize_datasets(self, datasets):
        splits = super().tokenize_datasets(datasets)
        length = self.max_history_sequence_len * self.n_digit + self.config["prompt_num"] + 1
        splits["train"] = FiveTasks(splits["train"], self.tokens, self.prompts, length)
        return splits
