# from logging import getLogger
# import os
# import json
# import numpy as np
# import torch
# from tqdm import tqdm
# from concurrent.futures import ThreadPoolExecutor, as_completed
# import requests
# from allrec.dataset import AbstractDataset


# class AbstractTokenizer:
#     """
#     推荐系统中 Tokenizer 的抽象基类.
#     用于把用户/物品/元数据转成 token 序列,提供给模型作为输入.

#     所有具体 Tokenizer(如 ID-based Tokenizer, Text Tokenizer)必须继承并实现
#     - _init_tokenizer()
#     - tokenize()
#     - vocab_size
#     - max_token_seq_len
#     """
#     def __init__(self, config: dict, dataset: AbstractDataset):
#         """
#         初始化 Tokenizer 基类.

#         参数:
#             config (dict): 配置字典,包含 tokenizer 的相关参数(例如最大序列长度,padding 策略等).
#             dataset (AbstractDataset): 数据集对象,提供用户-物品交互信息.
#         """
#         self.config = config
#         self.dataset = dataset
#         self.logger = getLogger()

#         # 终止符(End Of Sequence),由具体子类设置
#         self.ignored_label = -100

#         # collate_fn 用于 DataLoader 批量组装(collate)
#         # 一般需要为 train/val/test 定义不同的 batch 处理逻辑
#         self.collate_fn = {'train': None, 'val': None, 'test': None}
#         self.text_embs = None
#         self.image_embs = None

#     # ----------------- 抽象方法,需要子类实现 -----------------
#     def _init_tokenizer(self):
#         """
#         初始化 Tokenizer 的内部状态.
#         例如:建立词表,映射 ID -> token 等.
#         子类必须实现.
#         """
#         raise NotImplementedError('Tokenizer initialization not implemented.')


#     @property
#     def max_history_sequence_len(self):
#         """
#         返回 tokenizer 能处理的最大序列长度.
#         子类必须实现.
#         """
#         raise NotImplementedError('Maximum history sequence length not implemented.')

#     # ----------------- 公共方法 -----------------

#     def log(self, message, level='info'):
#         """
#         分布式安全的日志接口.
#         调用 allrec.utils.log 保证在多 GPU 环境下只打印一次日志.
#         """
#         from allrec.utils import log
#         return log(message, self.config['accelerator'], self.logger, level=level)


#     def _encode_img_embs(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
#         from transformers import SiglipModel, AutoProcessor
#         from PIL import Image
#         img_emb_file = os.path.join(emb_dir, f"{self.config['image_feature_extractor'].replace('/', '-')}_image_emb.json")
#         img_embs = None

#         if os.path.exists(img_emb_file):
#             with open(img_emb_file, "r") as f:
#                 img_embs = np.array(json.load(f), dtype=np.float32)
#                 self.log(
#                     f"[Tokenizer] Loaded cached image embeddings {img_embs.shape} from {img_emb_file}")
#             return img_embs
#         else:
#             self.download_images_from_dataset(dataset)
#             self.log(
#                 f"[Tokenizer] Extracting image embeddings with {self.config['image_feature_extractor']} ...")
#             image_feature_extractor = self.config['image_feature_extractor']
#             processor = AutoProcessor.from_pretrained(image_feature_extractor)
#             siglip_model = SiglipModel.from_pretrained(
#                 image_feature_extractor).to(self.config['device'])
#             siglip_model.eval()
#             emb_dim = siglip_model.config.vision_config.hidden_size
#             img_embs = []
#             for i in tqdm(range(1, dataset.n_items), desc="Encoding images"):
#                 img_path = os.path.join(
#                     dataset.cache_dir, "raw", "images", f"{i}.jpg")
#                 if not os.path.exists(img_path):
#                     img_embs.append(np.random.randn(
#                         emb_dim).astype(np.float32))
#                     self.log(
#                         f"[Tokenizer] Image not found: {img_path}, using random vector.")
#                     continue
#                 try:
#                     image = Image.open(img_path).convert("RGB")
#                     inputs = processor(images=image, return_tensors="pt").to(self.config["device"])

#                     with torch.no_grad():
#                         # 获取图像特征
#                         features = siglip_model.get_image_features(**inputs)
                        
#                         # 访问 features 中的具体字段(pooler_output 或 last_hidden_state)
#                         if hasattr(features, 'pooler_output'):
#                             img_emb = features.pooler_output
#                         else:
#                             img_emb = features.last_hidden_state

#                         # 将特征移动到 CPU 并转换为 NumPy 数组
#                         img_embs.append(img_emb.cpu().numpy().squeeze())
#                 except Exception as e:
#                     self.log(
#                         f"[Tokenizer] Failed to process image {img_path}:{e}")
#                     img_embs.append(np.random.randn(
#                         emb_dim).astype(np.float32))
#                     self.log(
#                         f"[Tokenizer] Failed to process image {img_path}, using random vector.")
            
#             img_embs = np.array(img_embs, dtype=np.float32)
#             # 释放资源
#             del siglip_model
#             del processor
#             with open(img_emb_file, "w") as f:
#                 json.dump(img_embs.tolist(), f, indent=4, ensure_ascii=False)
#             self.log(
#                 f"[Tokenizer] Saved image embeddings to {img_emb_file}")
#             self.log(
#                 f"[Tokenizer] Saved Image embeddings shape:{img_embs.shape}")
#             return img_embs

#     def _encode_text_embs(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
#         from sentence_transformers import SentenceTransformer
#         self.log(f"[Tokenizer] begin Encoding text embedding")
#         text_emb_file = os.path.join(emb_dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_text_emb.json")
#         text_embs = None

#         if os.path.exists(text_emb_file):
#             with open(text_emb_file, "r") as f:
#                 text_embs = np.array(json.load(f), dtype=np.float32)
#                 self.log(f"[Tokenizer] Loaded cached text embeddings {text_embs.shape} from {text_emb_file}")
#                 return text_embs
#         else:
#             self.log(
#                 f"[Tokenizer] Extracting text embeddings with {self.config['text_feature_extractor']} ...")
#             # 统计缺失元数据的数量
#             missing_meta_count = 0
#             meta_sentences = []

#             for i in range(1, dataset.n_items):
#                 # 根据 ID 获取对应的 asin
#                 asin = dataset.id_mapping['id2item'][i]
                
#                 # 从 item2meta 中获取元数据
#                 # 如果 asin 不存在,或者 item2meta 中没有该 asin 的 key,则视为缺失
#                 meta_content = dataset.item2meta.get(asin) if asin else None
                
#                 if meta_content:
#                     meta_sentences.append(meta_content)
#                 else:
#                     meta_sentences.append("没有元数据")
#                     missing_meta_count += 1

#             # 打印统计信息
#             self.log(f"[Tokenizer] 文本元数据统计: 总物品数 {dataset.n_items - 1}, "
#                     f"缺失文本元数据数 {missing_meta_count}, "
#                     f"填充比例 {missing_meta_count / (dataset.n_items - 1):.2%}")
#             sent_emb_model = SentenceTransformer(self.config['text_feature_extractor']).to(self.config["device"])
#             text_embs = sent_emb_model.encode(
#                 meta_sentences,
#                 convert_to_numpy=True,
#                 batch_size=32,
#                 show_progress_bar=True,
#                 device=self.config["device"]
#             )
#             del sent_emb_model
#             with open(text_emb_file, "w") as f:
#                 json.dump(text_embs.tolist(), f, indent=4, ensure_ascii=False)
#             self.log(
#                 f"[Tokenizer] Saved text embeddings to {text_emb_file}")
#             self.log(
#                 f"[Tokenizer] Saved text embeddings shape:{text_embs.shape}")
#             return text_embs


#     def download_images_from_dataset(self, dataset: AbstractDataset):
#         import time
#         """
#         从 dataset 获取 item2imgUrl & item2id,多线程下载图片,并进行下载验证.
#         遇到下载失败的情况会记录失败清单,后续编码阶段缺失图片会使用随机向量兜底.

#         参数:
#             dataset (AbstractDataset): 数据集对象
#                 - dataset.item2id: {asin -> int_id}
#                 - dataset.item2imgUrl: {asin -> img_url}
#                 - dataset.item2allmeta: {asin -> meta信息,至少要有 categories 和 imUrl}
#         """
#         item2imgUrl = dataset.item2imgUrl
#         item2id = dataset.id_mapping['item2id']
#         save_dir = os.path.join(dataset.cache_dir, "raw", "images")
#         timeout = 100
#         num_threads = 64
#         max_retries = 3

#         os.makedirs(save_dir, exist_ok=True)
#         failed = []   # 保存下载失败的 (asin, reason)

#         # ---------------- 单张图片下载 ----------------
#         def download_one(asin, url):

#             item_id = item2id.get(asin, None)
#             if item_id is None:
#                 return asin, "No item_id mapping"
#             if url is None:
#                 return asin, "No URL"

#             ext = os.path.splitext(url)[1].lower()
#             if ext not in [".jpg", ".jpeg", ".png", ".gif"]:
#                 ext = ".jpg"

#             filename = os.path.join(save_dir, f"{item_id}{ext}")

#             # 已经存在则跳过
#             if os.path.exists(filename):
#                 return None
#             last_error = ""
#             for attempt in range(max_retries):
#                 try:
#                     resp = requests.get(url, timeout=timeout)
#                     if resp.status_code == 200:
#                         if len(resp.content) > 0:
#                             with open(filename, "wb") as f:
#                                 f.write(resp.content)
#                             return None  # 成功
#                     elif resp.status_code == 404:
#                         last_error = "HTTP 404 (Not Found)"
#                         self.log(f"[Tokenizer] Image not found: {url}")
#                         return asin, last_error
#                     else:
#                         last_error = f"HTTP {resp.status_code}"
#                 except Exception as e:
#                     last_error = str(e)
#                 if attempt < max_retries - 1:
#                     time.sleep(attempt + 1)
#                 else:
#                     self.log(f"[Tokenizer] Failed after {max_retries} attempts,url:{url},Reason:{last_error}")
#                     return asin, last_error

#         # ---------------- 多线程下载 ----------------
#         with ThreadPoolExecutor(max_workers=num_threads) as executor:
#             futures = {
#                 executor.submit(download_one, asin, url): asin
#                 for asin, url in item2imgUrl.items()
#             }

#             for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading images"):
#                 result = future.result()
#                 if result:
#                     failed.append(result)

#         # ---------------- 保存失败清单 ----------------
#         if failed:
#             fail_file = os.path.join(save_dir, "failed.txt")
#             with open(fail_file, "w", encoding="utf-8") as f:
#                 for asin, reason in failed:
#                     f.write(f"{asin}\t{reason}\n")
#             self.log(f"[Tokenizer] ⚠️ 下载失败 {len(failed)} 条,详情见 {fail_file}")
#         else:
#             self.log("✅ 所有图片下载成功或已存在!")

#         # ---------------- 下载后统计 ----------------
#         all_files = os.listdir(save_dir)
#         total_images = len(all_files)
#         jpg_images = len([f for f in all_files if f.lower().endswith(".jpg")])

#         expected = len(item2imgUrl)

#         from collections import Counter
#         ext_counter = Counter(os.path.splitext(
#             f)[1].lower() for f in all_files)

#         self.log("\n===== 下载统计 =====")
#         self.log(f"[Tokenizer] 📦 物品总数: {expected}")
#         self.log(f"🖼️ 图片文件总数: {total_images}")
#         self.log(f"🖼️ JPG 文件数: {jpg_images}")

#         self.log("\n[Tokenizer] 📊 文件扩展名分布:")
#         for ext, count in ext_counter.items():
#             self.log(f"   {ext or '[无扩展名]'}: {count}")

#         if total_images == expected:
#             self.log("✅ 图片总数与物品数一致")
#         else:
#             self.log("⚠️ 图片总数与物品数不一致,可能有下载失败")

#         if jpg_images == expected:
#             self.log("✅ JPG 文件数与物品数一致")
#         else:
#             self.log("⚠️ JPG 文件数与物品数不一致,可能有非 jpg 格式或缺失")

#     def _compute_similarity_matrix(self, text_embs: np.ndarray, image_embs: np.ndarray, dir: str):
#         """
#         计算文本和图像的相似度矩阵,并进行归一化(到 [-1,1]),
#         同时打印排除对角线后的统计信息(max/min/mean/std).
#         """
#         import numpy as np
#         import os

#         text_similarity_matrix_file = os.path.join(dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_text_similarity_matrix.npy")
#         image_similarity_matrix_file = os.path.join(dir, f"{self.config['image_feature_extractor'].replace('/', '-')}_image_similarity_matrix.npy")
#         if os.path.exists(text_similarity_matrix_file) and os.path.exists(image_similarity_matrix_file):
#             text_similarity_matrix = np.load(text_similarity_matrix_file)
#             image_similarity_matrix = np.load(image_similarity_matrix_file)
#             self.log(f"[Tokenizer] Loaded cached similarity matrices from {text_similarity_matrix_file} and {image_similarity_matrix_file}")
#             return text_similarity_matrix, image_similarity_matrix

#         self.log("[Tokenizer] Computing similarity matrices ...")
#         # === 1️⃣ 计算相似度矩阵 ===
#         text_similarity_matrix_ori :np.ndarray= np.matmul(text_embs, text_embs.T)
#         image_similarity_matrix_ori :np.ndarray= np.matmul(image_embs, image_embs.T)

#         # === 2️⃣ 转为 float32 降低存储精度 ===
#         text_similarity_matrix :np.ndarray= text_similarity_matrix_ori.astype(np.float32)
#         image_similarity_matrix :np.ndarray= image_similarity_matrix_ori.astype(np.float32)

#         # === 3️⃣ 排除对角线后统计分布信息 ===
#         def compute_stats(matrix, name: str):
#             matrix_no_diag = matrix.copy()
#             np.fill_diagonal(matrix_no_diag, np.nan)
#             max_val = np.nanmax(matrix_no_diag)
#             min_val = np.nanmin(matrix_no_diag)
#             mean_val = np.nanmean(matrix_no_diag)
#             std_val = np.nanstd(matrix_no_diag)
#             self.log(f"[Tokenizer] {name} (excluding diagonal) → "
#                     f"max: {max_val:.4f}, min: {min_val:.4f}, mean: {mean_val:.4f}, std: {std_val:.4f}")
#             return min_val, max_val

#         text_min, text_max = compute_stats(text_similarity_matrix, "Text similarity matrix")
#         image_min, image_max = compute_stats(image_similarity_matrix, "Image similarity matrix")

#         # === 4️⃣ 归一化矩阵值到 [-1, 1] ===
#         text_similarity_matrix =2*(text_similarity_matrix - text_min) / (text_max - text_min + 1e-12)-1
#         image_similarity_matrix =2*(image_similarity_matrix - image_min) / (image_max - image_min + 1e-12)-1

#         # === 5️⃣ 保存矩阵 ===
#         np.save(text_similarity_matrix_file, text_similarity_matrix)
#         np.save(image_similarity_matrix_file, image_similarity_matrix)
#         self.log(f"[Tokenizer] Saved normalized similarity matrices to:")
#         self.log(f"  • {text_similarity_matrix_file}")
#         self.log(f"  • {image_similarity_matrix_file}")

#         # === 6️⃣ 打印归一化后的基本信息 ===
#         self.log(f"[Tokenizer] Normalized text matrix → range: [{text_similarity_matrix.min():.4f}, {text_similarity_matrix.max():.4f}]")
#         self.log(f"[Tokenizer] Normalized image matrix → range: [{image_similarity_matrix.min():.4f}, {image_similarity_matrix.max():.4f}]")

#         return text_similarity_matrix, image_similarity_matrix

#     def tokenize_datasets(self, datasets: dict) -> dict:
#         from datasets import load_from_disk
#         tokenized_datasets = {}
#         save_dir=os.path.join(self.dataset.cache_dir, "processed","tokenized_datasets",self.config['tokenizer_datasets_mode'])
#         os.makedirs(save_dir,exist_ok=True)
#         for split in datasets:
#             save_path=os.path.join(save_dir,split)
#             if os.path.exists(save_path):
#                 tokenized_datasets[split] = load_from_disk(save_path)
#                 self.log(f"[Tokenizer] Loaded cached {self.config['tokenizer_datasets_mode']} tokenized datasets from {save_path}")
#                 continue
#             tokenize_function = self.compression_tokenize_function if self.config['tokenizer_datasets_mode'] == "compression" else self.slide_window_tokenize_function
#             tokenized_datasets[split] = datasets[split].map(
#                 lambda t: tokenize_function(t, split),
#                 batched=True,
#                 batch_size=1,
#                 remove_columns=datasets[split].column_names,
#                 num_proc=None,
#                 desc=f'Tokenizing {split} set'
#             )
#             tokenized_datasets[split].save_to_disk(save_path)
#             self.log(f"[Tokenizer] Saved {self.config['tokenizer_datasets_mode']} tokenized datasets to {save_path}")

#         for split in datasets:
#             tokenized_datasets[split].set_format(type='torch')

#         return tokenized_datasets

#     def compression_tokenize_function(self, example: dict, split: str) -> dict:
#         """
#         根据数据集划分(train/val/test),把 item 序列转换成模型的输入格式,
#         并在训练集统计滑动窗口的数量.
#         """
#         max_item_seq_len = self.config['max_item_seq_len']
#         item_seq = example['item_seq'][0]

#         if split == 'train':
#             # 如果序列比 max_len 长,可以滑窗生成多个样本
#             n_return_examples = max(len(item_seq) - max_item_seq_len, 1)

#             # ① 开头部分(全序列预测)
#             # 序列长度为 max_item_seq_len + 1
#             head_seq = item_seq[:min(len(item_seq), max_item_seq_len + 1)]
#             input_ids, attention_mask, labels, seq_lens = self._tokenize_first_n_items(
#                 head_seq)
#             all_input_ids, all_attention_mask, all_labels, all_seq_lens = \
#                 [input_ids], [attention_mask], [labels], [seq_lens]

#             # ② 滑窗部分(只预测最后一个)
#             for i in range(1, n_return_examples):
#                 cur_seq = item_seq[i:i+max_item_seq_len+1]
#                 input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
#                     cur_seq)
#                 all_input_ids.append(input_ids)
#                 all_attention_mask.append(attention_mask)
#                 all_labels.append(labels)
#                 all_seq_lens.append(seq_lens)

#             # {
#             # "input_ids": [
#             #     [1, 2, 3],     # 窗口1(全序列预测)
#             #     [2, 3, 0]      # 窗口2(只预测最后一个)
#             # ],
#             # "attention_mask": [
#             #     [1, 1, 1],
#             #     [1, 1, 0]
#             # ],
#             # "labels": [
#             #     [2, 3, 4],     # 窗口1
#             #     [-100, 4, -100]# 窗口2
#             # ],
#             # "seq_lens": [3, 2]
#             # }
#             return {
#                 'input_ids': all_input_ids,
#                 'attention_mask': all_attention_mask,
#                 'labels': all_labels,
#                 'seq_lens': all_seq_lens,
#             }

#         else:  # 验证 / 测试集
#             tail_seq = item_seq[-(max_item_seq_len+1):]
#             input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
#                 tail_seq, pad_labels=False
#             )
#             # {
#             # "input_ids": [[1, 2, 3]],        # 输入序列
#             # "attention_mask": [[1, 1, 1]],   # 有效位置
#             # "labels": [[4]],                 # 只保留最后一个 label
#             # "seq_lens": [3]                  # 实际序列长度
#             # }
#             return {
#                 'input_ids': [input_ids],
#                 'attention_mask': [attention_mask],
#                 'labels': [labels[-1:]],
#                 'seq_lens': [seq_lens],
#             }


#     def _tokenize_first_n_items(self, item_seq: list) -> tuple:
#         """
#         把前 n 个物品序列转成 token 格式.
#         用于训练时:一次前向就能计算前 n 个预测的 loss.

#         参数:
#             item_seq (list): 用户的物品交互序列,例如 ["item_A", "item_B", "item_C"]

#         返回:
#             tuple: (input_ids, attention_mask, labels, seq_lens)
#                 - input_ids: list[int],输入 token 序列(补齐到 max_token_seq_len)
#                 - attention_mask: list[int],掩码 (1=有效, 0=padding)
#                 - labels: list[int],目标 token(预测下一个物品),无效位置用 ignored_label 填充
#                 - seq_lens: int,原始有效长度(不含 padding)
#         """
#         # 1. 输入 token 序列(去掉最后一个 item,因为要预测它)
#         input_ids = [self.item2id[item] for item in item_seq[:-1]]
#         seq_lens = len(input_ids)        # 实际序列长度
#         attention_mask = [1] * seq_lens  # 有效位置标记为 1

#         # 2. 补齐到 max_token_seq_len
#         pad_lens = self.max_history_sequence_len - seq_lens
#         input_ids.extend([0] * pad_lens)        # 0 作为 [PAD] token
#         attention_mask.extend([0] * pad_lens)   # padding 部分掩码设为 0

#         # 3. 构造 labels(预测目标 = 下一个物品)
#         labels = [self.item2id[item] for item in item_seq[1:]]  # 从第二个 item 开始
#         # 👉 对应关系: input_ids[i] → labels[i] (预测下一个物品)
#         labels.extend([self.ignored_label] * pad_lens)
#         # 👉 ignored_label = -100,表示这些位置在 loss 中会被忽略

#         # 4. 返回结果
#         return input_ids, attention_mask, labels, seq_lens

#     def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
#         """
#         把 item 序列转成 token 格式,但只预测最后一个物品.

#         参数:
#             item_seq (list): 用户的物品序列,例如 ["item_A", "item_B", "item_C"]
#             pad_labels (bool, default=True): 是否对 label 进行 padding

#         返回:
#             tuple: (input_ids, attention_mask, labels, seq_lens)
#                 - input_ids: list[int],输入 token 序列(补齐到 max_token_seq_len)
#                 - attention_mask: list[int],掩码 (1=有效, 0=padding)
#                 - labels: list[int],只在最后一个位置有目标 token,其余为 ignored_label
#                 - seq_lens: int,原始有效长度(不含 padding)
#         """
#         # 1. 输入序列(不包括最后一个 item,因为最后一个是预测目标)
#         input_ids = [self.item2id[item] for item in item_seq[:-1]]
#         seq_lens = len(input_ids)          # 实际长度
#         attention_mask = [1] * seq_lens    # 有效位置标记为 1
#         if seq_lens == 0:
#             self.log(f"[Tokenizer] Warning: seq_lens is 0, item_seq: {item_seq}")
#             self.log(f"[Tokenizer] input_ids: {input_ids}")
#             self.log(f"[Tokenizer] attention_mask: {attention_mask}")
            

#         # 2. 构造 labels
#         # 默认先填充为 ignored_label(不会计算 loss)
#         labels = [self.ignored_label] * seq_lens
#         # 只在最后一个位置标记真实目标(预测最后一个物品)
#         labels[-1] = self.item2id[item_seq[-1]]

#         # 3. 补齐到 max_token_seq_len
#         pad_lens = self.max_history_sequence_len - seq_lens
#         input_ids.extend([0] * pad_lens)        # [PAD] = 0
#         attention_mask.extend([0] * pad_lens)   # padding mask = 0

#         if pad_labels:   # 如果要求对 labels 也补齐
#             labels.extend([self.ignored_label] * pad_lens)

#         # 4. 返回结果
#         return input_ids, attention_mask, labels, seq_lens

#     def slide_window_tokenize_function(self, example: dict, split: str) -> dict:
#         max_item_seq_len = self.config['max_item_seq_len']
#         item_seq = example['item_seq'][0]

#         if split == "train":
#             all_input_ids = []
#             all_attention_mask = []
#             all_labels = []
#             all_seq_lens = []
#             for i in range(1, len(item_seq)):
#                 start_idx = max(0, i - max_item_seq_len)
#                 cur_seq = item_seq[start_idx:i+1]
#                 input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
#                     cur_seq)
#                 all_input_ids.append(input_ids)
#                 all_attention_mask.append(attention_mask)
#                 all_labels.append(labels)
#                 all_seq_lens.append(seq_lens)
#             return {
#                 'input_ids': all_input_ids,
#                 'attention_mask': all_attention_mask,
#                 'labels': all_labels,
#                 'seq_lens': all_seq_lens,
#             }
#         else:
#             tail_seq = item_seq[-(max_item_seq_len+1):]
#             input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
#                 tail_seq, pad_labels=False)
#             return {
#                 'input_ids': [input_ids],
#                 'attention_mask': [attention_mask],
#                 'labels': [labels[-1:]],
#                 'seq_lens': [seq_lens],
#             }



from logging import getLogger
import os
import re
import json
from typing import Any, Literal
import numpy as np
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from allrec.dataset import AbstractDataset


class AbstractTokenizer:
    """
    推荐系统 tokenizer 的统一抽象层.

    职责:
        - 把原始 item 序列转成模型可直接使用的 `input_ids`, `attention_mask`, `labels`, `seq_lens`.
        - 在需要时提供图像, 文本等辅助特征编码.
        - 维护 DataLoader 使用的 `collate_fn`.

    关键 batch 字段约定:
        input_ids: list[int] 或 torch.LongTensor, [L] 或 [B, L].
        attention_mask: list[int] 或 torch.LongTensor, [L] 或 [B, L]. 1 表示有效位置, 0 表示 padding.
        labels: list[int] 或 torch.LongTensor, [L], [1], [B, L] 或 [B, 1].
        seq_lens: int 或 torch.LongTensor, 标量或 [B]. 表示真实历史长度, 不含 padding.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        """
        初始化 tokenizer 基类.

        参数:
            config: 配置字典, 包含最大序列长度, tokenizer 模式等参数.
            dataset: 数据集对象, 提供用户交互序列与物品映射.
        """
        self.config = config
        self.dataset = dataset
        self.logger = getLogger()

        # labels 中的忽略值. CrossEntropyLoss 会跳过该位置.
        self.ignored_label = -100

        # DataLoader 的 batch 组装函数, 可按 train, val, test 分开设置.
        self.collate_fn = {'train': None, 'val': None, 'test': None}
        self.text_embs = None
        self.image_embs = None

    # ----------------- 抽象方法, 需要子类实现 -----------------
    def _init_tokenizer(self):
        """
        初始化 tokenizer 内部状态, 例如词表, 额外 token 或多模态缓存.
        """
        raise NotImplementedError('Tokenizer initialization not implemented.')


    @property
    def max_history_sequence_len(self):
        """
        返回 tokenizer 支持的最大历史序列长度 L.
        """
        raise NotImplementedError('Maximum history sequence length not implemented.')

    # ----------------- 公共方法 -----------------

    def log(self, message, level='info'):
        """
        分布式安全日志接口. 仅主进程打印.
        """
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)


    @staticmethod
    def _validate_item_embeddings(values, path, rows, width=None):
        if (values.ndim != 2 or values.shape[0] != rows or values.shape[1] == 0
                or (width is not None and values.shape[1] != width)):
            raise ValueError(
                f"{path} 向量形状错误，期望 ({rows}, {width or 'D>0'})，实际 {values.shape}，请重新生成"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{path} 包含非有限值，请重新生成向量")

    def _read_sasrec_plus_embeddings(self, emb_dir):
        path = os.path.join(emb_dir, "SASRec_plus_item_collaborative_embs.json")
        with open(path) as f:
            values = np.asarray(json.load(f), dtype=np.float32)
        # SASRec_plus 导出的第 0 行是 PAD。
        self._validate_item_embeddings(values, path, self.dataset.n_items)
        return values

    def _encode_img_embs(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
        from transformers import SiglipModel, AutoProcessor
        from PIL import Image
        os.makedirs(emb_dir, exist_ok=True)
        img_emb_file = os.path.join(emb_dir, f"{self.config['image_feature_extractor'].replace('/', '-')}_image_emb.json")
        expected_dim = 1152 if self.config['image_feature_extractor'] == "google/siglip-so400m-patch14-384" else None

        if os.path.exists(img_emb_file):
            with open(img_emb_file, "r") as f:
                img_embs = np.array(json.load(f), dtype=np.float32)
                self._validate_item_embeddings(img_embs, img_emb_file, dataset.n_items - 1, expected_dim)
                self.log(
                    f"[Tokenizer] Loaded cached image embeddings {img_embs.shape} from {img_emb_file}")
            return img_embs
        else:
            # MicroLens 等数据集可能已经在 dataset.cache_dir/raw/images/{i}.jpg 准备好本地图片.
            # 这种情况下不需要走 download_images_from_dataset() 的网络下载逻辑.
            images_dir = dataset.images_dir
            expected = max(0, int(dataset.n_items) - 1)
            local_ready = False
            try:
                if expected > 0 and os.path.isdir(images_dir):
                    existing = [n for n in os.listdir(images_dir) if n.lower().endswith(".jpg")]
                    # 只要大部分存在就认为 ready(缺失的仍会回退到随机向量)
                    local_ready = len(existing) >= max(1, int(0.8 * expected))
                    if local_ready:
                        self.log(f"[Tokenizer] Local images ready ({len(existing)}/{expected} jpg) at {images_dir}, skip downloading.")
            except Exception as e:
                self.log(f"[Tokenizer] Local image readiness check failed: {e}", level="warning")

            if not local_ready:
                # 只有在 item2imgUrl 中存在可用的 http(s) URL 时才尝试下载
                has_http_urls = False
                try:
                    if getattr(dataset, "item2imgUrl", None):
                        for url in dataset.item2imgUrl.values():
                            if isinstance(url, str) and (url.startswith("http://") or url.startswith("https://")):
                                has_http_urls = True
                                break
                except Exception:
                    has_http_urls = False

                if has_http_urls:
                    self.download_images_from_dataset(dataset)
                else:
                    self.log("[Tokenizer] 没有可下载的图片链接，将检查本地图片。", level="warning")
            if not any(os.path.isfile(os.path.join(images_dir, f"{i}.jpg"))
                       for i in range(1, dataset.n_items)):
                raise ValueError(f"全部 {expected} 个物品均缺少图片，请检查下载和 ID 映射目录 {images_dir}")
            self.log(
                f"[Tokenizer] Extracting image embeddings with {self.config['image_feature_extractor']} ...")
            image_feature_extractor = self.config['image_feature_extractor']
            processor = AutoProcessor.from_pretrained(image_feature_extractor)
            siglip_model = SiglipModel.from_pretrained(
                image_feature_extractor).to(self.config['device'])
            siglip_model.eval()
            emb_dim = siglip_model.config.vision_config.hidden_size
            img_embs = []
            missing = failed = 0
            for i in tqdm(range(1, dataset.n_items), desc="Encoding images"):
                img_path = os.path.join(
                    images_dir, f"{i}.jpg")
                if not os.path.isfile(img_path):
                    missing += 1
                    img_embs.append(np.random.randn(
                        emb_dim).astype(np.float32))
                    self.log(
                        f"[Tokenizer] Image not found: {img_path}, using random vector.")
                    continue
                try:
                    image = Image.open(img_path).convert("RGB")
                    inputs = processor(images=image, return_tensors="pt").to(self.config["device"])

                    with torch.no_grad():
                        # 获取图像特征
                        features = siglip_model.get_image_features(**inputs)
                        
                        # 访问 features 中的具体字段(pooler_output 或 last_hidden_state)
                        if torch.is_tensor(features):
                            img_emb = features
                        elif hasattr(features, 'pooler_output'):
                            img_emb = features.pooler_output
                        else:
                            img_emb = features.last_hidden_state

                        # 将特征移动到 CPU 并转换为 NumPy 数组
                        vector = img_emb.float().cpu().numpy().squeeze()
                        if vector.shape != (emb_dim,) or not np.isfinite(vector).all():
                            raise ValueError("图片向量维度异常或包含非有限值")
                        img_embs.append(vector)
                except Exception as e:
                    failed += 1
                    self.log(
                        f"[Tokenizer] Failed to process image {img_path}:{e}")
                    img_embs.append(np.random.randn(
                        emb_dim).astype(np.float32))
                    self.log(
                        f"[Tokenizer] Failed to process image {img_path}, using random vector.")
            
            successful = expected - missing - failed
            self.log(f"[Tokenizer] 图片总数 {expected}，成功 {successful}，"
                     f"缺失 {missing} ({missing/expected:.2%})，编码失败 {failed} ({failed/expected:.2%})")
            if not successful:
                raise ValueError("没有成功编码的图片，已停止写入共享图片向量缓存。")
            img_embs = np.array(img_embs, dtype=np.float32)
            # 释放资源
            del siglip_model
            del processor
            self._validate_item_embeddings(img_embs, img_emb_file, dataset.n_items - 1, expected_dim)
            with open(img_emb_file, "w") as f:
                json.dump(img_embs.tolist(), f, indent=4, ensure_ascii=False)
            self.log(
                f"[Tokenizer] Saved image embeddings to {img_emb_file}")
            self.log(
                f"[Tokenizer] Saved Image embeddings shape:{img_embs.shape}")
            return img_embs

    def _encode_text_embs(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
        from sentence_transformers import SentenceTransformer
        self.log(f"[Tokenizer] begin Encoding text embedding")
        os.makedirs(emb_dir, exist_ok=True)
        text_emb_file = os.path.join(emb_dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_text_emb.json")
        expected_dim = 768 if self.config['text_feature_extractor'] == "sentence-transformers/sentence-t5-base" else None

        if os.path.exists(text_emb_file):
            with open(text_emb_file, "r") as f:
                text_embs = np.array(json.load(f), dtype=np.float32)
                self._validate_item_embeddings(text_embs, text_emb_file, dataset.n_items - 1, expected_dim)
                self.log(f"[Tokenizer] Loaded cached text embeddings {text_embs.shape} from {text_emb_file}")
                return text_embs
        else:
            self.log(
                f"[Tokenizer] Extracting text embeddings with {self.config['text_feature_extractor']} ...")
            # 统计缺失元数据的数量
            missing_meta_count = 0
            meta_sentences = []
            # 空标题等字段仍可能保留 [Title]: 这类标签。
            field_label = re.compile(r"\[(?:Title|Price|Brand|Features?|Category|Categories|Details)\]:")
            metadata = dataset.item2meta or {}

            for i in range(1, dataset.n_items):
                # 根据 ID 获取对应的 asin
                asin = dataset.id_mapping['id2item'][i]
                
                # 从 item2meta 中获取元数据
                # 如果 asin 不存在,或者 item2meta 中没有该 asin 的 key,则视为缺失
                meta_content = metadata.get(asin) if asin else None

                meta_sentences.append(meta_content or "")
                if not meta_content or not field_label.sub("", meta_content).strip():
                    missing_meta_count += 1

            if missing_meta_count == len(meta_sentences):
                raise ValueError("所有物品文本均为空，已停止编码和写入共享文本向量缓存。")
            # 打印统计信息
            self.log(f"[Tokenizer] 文本元数据统计: 总物品数 {dataset.n_items - 1}, "
                    f"缺失文本元数据数 {missing_meta_count}, "
                    f"缺失比例 {missing_meta_count / (dataset.n_items - 1):.2%}")
            sent_emb_model = SentenceTransformer(self.config['text_feature_extractor']).to(self.config["device"])
            text_embs = sent_emb_model.encode(
                meta_sentences,
                convert_to_numpy=True,
                batch_size=64,
                show_progress_bar=True,
                device=self.config["device"]
            )
            del sent_emb_model
            self._validate_item_embeddings(text_embs, text_emb_file, dataset.n_items - 1, expected_dim)
            with open(text_emb_file, "w") as f:
                json.dump(text_embs.tolist(), f, indent=4, ensure_ascii=False)
            self.log(
                f"[Tokenizer] Saved text embeddings to {text_emb_file}")
            self.log(
                f"[Tokenizer] Saved text embeddings shape:{text_embs.shape}")
            return text_embs


    def download_images_from_dataset(self, dataset: AbstractDataset):
        import time
        """
        从 dataset 获取 item2imgUrl & item2id,多线程下载图片,并进行下载验证.
        遇到下载失败的情况会记录失败清单,后续编码阶段缺失图片会使用随机向量兜底.

        参数:
            dataset (AbstractDataset): 数据集对象
                - dataset.item2id: {asin -> int_id}
                - dataset.item2imgUrl: {asin -> img_url}
                - dataset.item2allmeta: {asin -> meta信息,至少要有 categories 和 imUrl}
        """
        item2imgUrl = dataset.item2imgUrl
        item2id = dataset.id_mapping['item2id']
        save_dir = dataset.images_dir
        timeout = 50
        num_threads = 200
        max_retries = 3

        os.makedirs(save_dir, exist_ok=True)
        failed = []   # 保存下载失败的 (asin, reason)

        # ---------------- 单张图片下载 ----------------
        def download_one(asin, url) :

            item_id = item2id.get(asin, None)
            if item_id is None:   
                return asin, "No item_id mapping"
            if url is None:
                return asin, "No URL"

            ext = os.path.splitext(url)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png", ".gif"]:
                ext = ".jpg"

            filename = os.path.join(save_dir, f"{item_id}{ext}")

            # 已经存在则跳过
            if os.path.exists(filename):
                return None
            last_error = ""
            for attempt in range(max_retries):
                try:
                    resp = requests.get(url, timeout=timeout)
                    if resp.status_code == 200:
                        if len(resp.content) > 0:
                            with open(filename, "wb") as f:
                                f.write(resp.content)
                            return None  # 成功
                    elif resp.status_code == 404:
                        last_error = "HTTP 404 (Not Found)"
                        self.log(f"[Tokenizer] Image not found: {url}")
                        return asin, last_error
                    else:
                        last_error = f"HTTP {resp.status_code}"
                except Exception as e:
                    last_error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(attempt + 1)
                else:
                    self.log(f"[Tokenizer] Failed after {max_retries} attempts,url:{url},Reason:{last_error}")
                    return asin, last_error

        # ---------------- 多线程下载 ----------------
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {
                executor.submit(download_one, asin, url): asin
                for asin, url in item2imgUrl.items()
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading images"):
                result = future.result()
                if result:
                    failed.append(result)

        # ---------------- 保存失败清单 ----------------
        if failed:
            fail_file = os.path.join(save_dir, "failed.txt")
            with open(fail_file, "w", encoding="utf-8") as f:
                for asin, reason in failed:
                    f.write(f"{asin}\t{reason}\n")
            self.log(f"[Tokenizer] ⚠️ 下载失败 {len(failed)} 条，详情见 {fail_file}")
        else:
            self.log("✅ 所有图片下载成功或已存在！")

        # ---------------- 下载后统计 ----------------
        all_files = os.listdir(save_dir)
        total_images = len(all_files)
        jpg_images = len([f for f in all_files if f.lower().endswith(".jpg")])

        expected = len(item2imgUrl)

        from collections import Counter
        ext_counter = Counter(os.path.splitext(
            f)[1].lower() for f in all_files)

        self.log("\n===== 下载统计 =====")
        self.log(f"[Tokenizer] 📦 物品总数: {expected}")
        self.log(f"🖼️ 图片文件总数: {total_images}")
        self.log(f"🖼️ JPG 文件数: {jpg_images}")

        self.log("\n[Tokenizer] 📊 文件扩展名分布:")
        for ext, count in ext_counter.items():
            self.log(f"   {ext or '[无扩展名]'}: {count}")

        if total_images == expected:
            self.log("✅ 图片总数与物品数一致")
        else:
            self.log("⚠️ 图片总数与物品数不一致，可能有下载失败")

        if jpg_images == expected:
            self.log("✅ JPG 文件数与物品数一致")
        else:
            self.log("⚠️ JPG 文件数与物品数不一致，可能有非 jpg 格式或缺失")

    def _compute_similarity_matrix(self, text_embs: np.ndarray, image_embs: np.ndarray, dir: str):
        """
        计算文本和图像的相似度矩阵,并进行归一化(到 [-1,1]),
        同时打印排除对角线后的统计信息(max/min/mean/std).
        """
        import numpy as np
        import os

        text_similarity_matrix_file = os.path.join(dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_text_similarity_matrix.npy")
        image_similarity_matrix_file = os.path.join(dir, f"{self.config['image_feature_extractor'].replace('/', '-')}_image_similarity_matrix.npy")
        if os.path.exists(text_similarity_matrix_file) and os.path.exists(image_similarity_matrix_file):
            text_similarity_matrix = np.load(text_similarity_matrix_file)
            image_similarity_matrix = np.load(image_similarity_matrix_file)
            self.log(f"[Tokenizer] Loaded cached similarity matrices from {text_similarity_matrix_file} and {image_similarity_matrix_file}")
            return text_similarity_matrix, image_similarity_matrix

        self.log("[Tokenizer] Computing similarity matrices ...")
        # === 1️⃣ 计算相似度矩阵 ===
        text_similarity_matrix_ori :np.ndarray= np.matmul(text_embs, text_embs.T)
        image_similarity_matrix_ori :np.ndarray= np.matmul(image_embs, image_embs.T)

        # === 2️⃣ 转为 float32 降低存储精度 ===
        text_similarity_matrix :np.ndarray= text_similarity_matrix_ori.astype(np.float32)
        image_similarity_matrix :np.ndarray= image_similarity_matrix_ori.astype(np.float32)

        # === 3️⃣ 排除对角线后统计分布信息 ===
        def compute_stats(matrix, name: str):
            matrix_no_diag = matrix.copy()
            np.fill_diagonal(matrix_no_diag, np.nan)
            max_val = np.nanmax(matrix_no_diag)
            min_val = np.nanmin(matrix_no_diag)
            mean_val = np.nanmean(matrix_no_diag)
            std_val = np.nanstd(matrix_no_diag)
            self.log(f"[Tokenizer] {name} (excluding diagonal) → "
                    f"max: {max_val:.4f}, min: {min_val:.4f}, mean: {mean_val:.4f}, std: {std_val:.4f}")
            return min_val, max_val

        text_min, text_max = compute_stats(text_similarity_matrix, "Text similarity matrix")
        image_min, image_max = compute_stats(image_similarity_matrix, "Image similarity matrix")

        # === 4️⃣ 归一化矩阵值到 [-1, 1] ===
        text_similarity_matrix =2*(text_similarity_matrix - text_min) / (text_max - text_min + 1e-12)-1
        image_similarity_matrix =2*(image_similarity_matrix - image_min) / (image_max - image_min + 1e-12)-1

        # === 5️⃣ 保存矩阵 ===
        np.save(text_similarity_matrix_file, text_similarity_matrix)
        np.save(image_similarity_matrix_file, image_similarity_matrix)
        self.log(f"[Tokenizer] Saved normalized similarity matrices to:")
        self.log(f"  • {text_similarity_matrix_file}")
        self.log(f"  • {image_similarity_matrix_file}")

        # === 6️⃣ 打印归一化后的基本信息 ===
        self.log(f"[Tokenizer] Normalized text matrix → range: [{text_similarity_matrix.min():.4f}, {text_similarity_matrix.max():.4f}]")
        self.log(f"[Tokenizer] Normalized image matrix → range: [{image_similarity_matrix.min():.4f}, {image_similarity_matrix.max():.4f}]")

        return text_similarity_matrix, image_similarity_matrix

    def tokenize_datasets(self, datasets: dict) -> dict:
        """
        将 train, val, test 三个切分的原始序列数据转成 tokenized 数据集.

        参数:
            datasets: dict[str, Dataset]. 每条样本至少包含 `item_seq`.

        返回:
            dict[str, Dataset]. 每条样本通常包含:
                - input_ids: [n_windows, L].
                - attention_mask: [n_windows, L].
                - labels: [n_windows, L] 或 [n_windows, 1].
                - seq_lens: [n_windows].
        """
        return self._tokenize_with_cache(datasets)

    def _sequence_cache_dir(self, model=None, kind="tokenized_datasets"):
        root = self.dataset.processed_dir
        if model:
            root = os.path.join(root, model)
        name = f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        return os.path.join(root, kind, name)

    def _tokenize_with_cache(self, datasets, model=None, *, validate_loaded=None, after_save=None):
        """按 split 读写缓存，专用模型保留自己的分词函数和校验逻辑。"""
        from datasets import load_from_disk
        tokenized_datasets = {}
        save_dir = self._sequence_cache_dir(model)
        cache_name = os.path.basename(save_dir)
        os.makedirs(save_dir, exist_ok=True)
        for split in datasets:
            save_path=os.path.join(save_dir,split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                if validate_loaded is not None:
                    validate_loaded(tokenized_datasets[split], split)
                self.log(f"[Tokenizer] Loaded cached {cache_name} tokenized datasets from {save_path}")
                continue
            tokenize_function = self.compression_tokenize_function if self.config['tokenizer_datasets_mode'] == "compression" else self.slide_window_tokenize_function
            tokenized_datasets[split] = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f'Tokenizing {split} set'
            )
            tokenized_datasets[split].save_to_disk(save_path)
            if after_save is not None:
                after_save(save_dir)
            self.log(f"[Tokenizer] Saved {cache_name} tokenized datasets to {save_path}")

        for split in datasets:
            tokenized_datasets[split].set_format(type='torch')

        return tokenized_datasets

    def compression_tokenize_function(self, example: dict, split: str) -> dict:
        """
        compression 模式下的 tokenization 逻辑.

        训练集会返回多个窗口:
            - 第 1 个窗口使用 `_tokenize_first_n_items`, 对整个窗口内的每个位置都做 next-item 监督.
            - 后续窗口使用 `_tokenize_later_items`, 只监督窗口最后一个位置.

        验证与测试集只保留最后一个目标 item, 因此 `labels` 的形状为 [1].
        """
        max_item_seq_len = self.config['max_item_seq_len']
        item_seq = example['item_seq'][0]

        if split == 'train':
            # 如果序列长度超过 max_item_seq_len, 就继续向后滑窗生成多个训练样本.
            n_return_examples = max(len(item_seq) - max_item_seq_len, 1)

            # 1. 开头窗口执行全序列 next-item 监督.
            head_seq = item_seq[:min(len(item_seq), max_item_seq_len + 1)]
            input_ids, attention_mask, labels, seq_lens = self._tokenize_first_n_items(
                head_seq)
            all_input_ids, all_attention_mask, all_labels, all_seq_lens = \
                [input_ids], [attention_mask], [labels], [seq_lens]

            # 2. 后续窗口仅监督窗口末尾的目标 item.
            for i in range(1, n_return_examples):
                cur_seq = item_seq[i:i+max_item_seq_len+1]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                    cur_seq)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)

            # {
            # "input_ids": [
            #     [1, 2, 3],     # 窗口1(全序列预测)
            #     [2, 3, 0]      # 窗口2(只预测最后一个)
            # ],
            # "attention_mask": [
            #     [1, 1, 1],
            #     [1, 1, 0]
            # ],
            # "labels": [
            #     [2, 3, 4],     # 窗口1
            #     [-100, 4, -100]# 窗口2
            # ],
            # "seq_lens": [3, 2]
            # }
            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels,
                'seq_lens': all_seq_lens,
            }

        else:  # val 或 test.
            tail_seq = item_seq[-(max_item_seq_len+1):]
            input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                tail_seq, pad_labels=False
            )
            # {
            # "input_ids": [[1, 2, 3]],        # 输入序列
            # "attention_mask": [[1, 1, 1]],   # 有效位置
            # "labels": [[4]],                 # 只保留最后一个 label
            # "seq_lens": [3]                  # 实际序列长度
            # }
            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels[-1:]],
                'seq_lens': [seq_lens],
            }


    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        """
        将一个长度为 n+1 的交互序列转成全序列监督样本.

        参数:
            item_seq: 原始 item 序列, 长度为 n+1.

        返回:
            tuple:
                input_ids: list[int], [L].
                attention_mask: list[int], [L].
                labels: list[int], [L]. 每个有效位置都预测下一个 item.
                seq_lens: int. 有效历史长度, 不含 padding.
        """
        # 输入序列去掉最后一个 item, 因为它是最终要预测的目标.
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)        # 实际序列长度
        attention_mask = [1] * seq_lens  # 有效位置标记为 1

        # 补齐到最大历史长度 L.
        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids.extend([0] * pad_lens)        # 0 作为 [PAD] token
        attention_mask.extend([0] * pad_lens)   # padding 部分掩码设为 0

        # labels[i] 对应 input_ids[i] 的下一物品监督目标.
        labels = [self.item2id[item] for item in item_seq[1:]]  # 从第二个 item 开始
        labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        """
        将交互序列转成仅监督最后一个目标 item 的样本.

        参数:
            item_seq: 原始 item 序列, 最后一个元素为监督目标.
            pad_labels: 是否把 labels 补齐到 [L].

        返回:
            tuple:
                input_ids: list[int], [L].
                attention_mask: list[int], [L].
                labels: list[int], [L] 或 [seq_lens]. 只有最后一个有效位置是目标 item.
                seq_lens: int. 有效历史长度.
        """
        # 输入部分不包含最后一个 item, 因为最后一个 item 是监督目标.
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)          # 实际长度
        attention_mask = [1] * seq_lens    # 有效位置标记为 1
        if seq_lens == 0:
            self.log(f"[Tokenizer] Warning: seq_lens is 0, item_seq: {item_seq}")
            self.log(f"[Tokenizer] input_ids: {input_ids}")
            self.log(f"[Tokenizer] attention_mask: {attention_mask}")
            

        # 先把所有位置默认标成 ignored_label.
        labels = [self.ignored_label] * seq_lens
        # 仅最后一个有效位置保留真实目标 id.
        labels[-1] = self.item2id[item_seq[-1]]

        # 补齐到最大历史长度 L.
        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids.extend([0] * pad_lens)        # [PAD] = 0
        attention_mask.extend([0] * pad_lens)   # padding mask = 0

        if pad_labels:   # 如果需要, labels 也补齐到 [L].
            labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def slide_window_tokenize_function(self, example: dict, split: str) -> dict:
        """
        slide_window 模式下的 tokenization 逻辑.

        训练集会为序列中的每个位置生成一个窗口样本.
        验证与测试集仅保留尾部窗口, 且 labels 形状为 [1].
        """
        max_item_seq_len = self.config['max_item_seq_len']
        item_seq = example['item_seq'][0]

        if split == "train":
            all_input_ids = []
            all_attention_mask = []
            all_labels = []
            all_seq_lens = []
            for i in range(1, len(item_seq)):
                start_idx = max(0, i - max_item_seq_len)
                cur_seq = item_seq[start_idx:i+1]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                    cur_seq)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels,
                'seq_lens': all_seq_lens,
            }
        else:
            tail_seq = item_seq[-(max_item_seq_len+1):]
            input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                tail_seq, pad_labels=False)
            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels[-1:]],
                'seq_lens': [seq_lens],
            }
