import random
import os
import gzip
import json
from tqdm import tqdm
from collections import defaultdict
import numpy as np
from typing import Optional

from allrec.dataset import AbstractDataset
from allrec.utils import download_file, clean_text

# 实验成本太高,不再支持图像模态
class AmazonReviews2023(AbstractDataset):
    """
    Amazon Reviews 2023 数据集封装类.

    参数:
        config (dict): 数据集配置字典, 至少包含 `category`, `cache_dir`, `5_core_filter` 等字段.

    属性:
        category (str): 当前加载的 Amazon 子类别名称.
        use_5_core (bool): 是否启用 5-core 过滤.
        core_k (int | None): 5-core 过滤阈值, 未启用时为 `None`.
        cache_dir (str): 当前类别与过滤策略对应的缓存目录.
    """
    def __init__(self, config: dict):
        # 调用父类 AbstractDataset 的构造函数,
        # 把 config 传递给基类进行通用初始化(例如 logger,accelerator 等)
        super(AmazonReviews2023, self).__init__(config)

        if config.get("model") == "MMPGR":
            raise ValueError("MMPGR 始终需要文本和图片，AmazonReviews2023 适配器未提供图片。")
        if config.get("modality") in ("image", "multimodal"):
            raise ValueError(
                f"AmazonReviews2023 不支持 modality={config['modality']!r}，当前适配器未提供图片，请选择不依赖图片的模型或配置。"
            )
        # 类别映射字典, 下载时使用相应的值,缓存时使用原来的键

        self.category_reviews_url_map = {
        'Beauty': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz',
        'Sports_and_Outdoors': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Sports_and_Outdoors.jsonl.gz',
        'Toys_and_Games': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Toys_and_Games.jsonl.gz',
        'Industrial_and_Scientific': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Industrial_and_Scientific.jsonl.gz',
        'Musical_Instruments': "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Musical_Instruments.jsonl.gz",
        "Cell_Phones_and_Accessories": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Cell_Phones_and_Accessories.jsonl.gz",
        "Movies_and_TV": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz"
        }

        self.category_meta_url_map = {
        'Beauty': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz',
        'Sports_and_Outdoors': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Sports_and_Outdoors.jsonl.gz',
        'Toys_and_Games': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Toys_and_Games.jsonl.gz',
        'Industrial_and_Scientific': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Industrial_and_Scientific.jsonl.gz',
        'Musical_Instruments': "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Musical_Instruments.jsonl.gz",
        "Cell_Phones_and_Accessories": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl.gz",
        "Movies_and_TV": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Movies_and_TV.jsonl.gz"
        }

        # 1. 从配置中读取数据集类别(Books, Electronics...)
        self.category = config['category']
        self.use_5_core = config['5_core_filter']
        if self.use_5_core:
            self.core_k = 5
        else:
            self.core_k = None

        self._check_available_category()

        self.log(f'[DATASET] Amazon Reviews 2023 for category: {self.category}')
        self.log(f'[DATASET] 5-core filtering: {self.use_5_core}, core_k: {self.core_k}')

        # 注意:5-core 与非 5-core 必须隔离缓存,否则会串
        split_name = 'core5' if self.use_5_core else 'full'
        self._set_cache_dirs("AmazonReviews2023", self.category, split_name)

        self._download_and_process_raw()

    def _check_available_category(self):
        available_categories = list(self.category_reviews_url_map.keys())
        assert self.category in available_categories, \
            f'Category "{self.category}" not available. Available categories: {available_categories}'


    def _download_raw(self, path: str, file_type: str = 'reviews') -> str:
        if file_type == 'reviews':
            url = self.category_reviews_url_map[self.category]
        elif file_type == 'meta':
            url = self.category_meta_url_map[self.category]
        else:
            raise ValueError(f'Invalid type: {file_type}')

        base_name = os.path.basename(url)
        local_filepath = os.path.join(path, base_name)

        if not os.path.exists(local_filepath):
            download_file(url, local_filepath)

        return local_filepath


    def _parse_gz(self, path: str):
        """
        解析 Amazon 2023 的 jsonl.gz 文件.
        每一行都是一个 JSON object.
        """
        with gzip.open(path, 'rt', encoding='utf-8') as g:
            for line in g:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def _load_reviews(self, path: str) -> list:
        self.log('[DATASET] Loading reviews (2023 format)...')

        reviews = []
        total_reviews = sum(1 for _ in self._parse_gz(path))

        for inter in tqdm(self._parse_gz(path), total=total_reviews, desc='Loading reviews', unit='review'):
            user = inter['user_id']

            # 关键:2023 要用 parent_asin 和 meta 对齐
            item = inter['parent_asin']

            # 时间戳是 sort_timestamp会报错,所以用timestamp
            timestamp = int(inter['timestamp'])

            reviews.append((user, item, timestamp))

        return reviews

    def _apply_k_core(self, reviews: list[tuple], k: int = 5) -> list:
        """
        迭代做 user/item 双边 k-core 过滤.
        每一轮迭代打印一次过滤信息.
        """
        self.log(f'[DATASET] Applying iterative {k}-core filtering...')

        prev_len = -1
        cur_reviews = reviews
        iteration = 0

        while prev_len != len(cur_reviews):
            iteration += 1
            prev_len = len(cur_reviews)

            user_count = defaultdict(int)
            item_count = defaultdict(int)

            for u, i, _ in cur_reviews:
                user_count[u] += 1
                item_count[i] += 1

            new_reviews = [
                (u, i, t)
                for (u, i, t) in cur_reviews
                if user_count[u] >= k and item_count[i] >= k
            ]

            user_set = {u for u, _, _ in new_reviews}
            item_set = {i for _, i, _ in new_reviews}

            print(
                f'[K-CORE] Iteration {iteration}: '
                f'before={len(cur_reviews)}, '
                f'after={len(new_reviews)}, '
                f'users={len(user_set)}, '
                f'items={len(item_set)}'
            )

            cur_reviews = new_reviews

        user_set = {u for u, _, _ in cur_reviews}
        item_set = {i for _, i, _ in cur_reviews}
        self.log(
            f'[DATASET] After {k}-core filtering: '
            f'{len(cur_reviews)} interactions, {len(user_set)} users, {len(item_set)} items'
        )
        return cur_reviews


    def _get_item_seqs(self, reviews: list[tuple]) -> dict:
        item_seqs = defaultdict(list)

        for user, item, timestamp in reviews:
            item_seqs[user].append((item, timestamp))

        for user, item_time in item_seqs.items():
            item_time.sort(key=lambda x: x[1])
            item_seqs[user] = [item for item, _ in item_time]

        return item_seqs

    def _remap_ids(self, item_seqs: dict) -> tuple[dict, dict]:
        self.log('[DATASET] Remapping user and item IDs...')

        for user, items in item_seqs.items():
            if user not in self.id_mapping['user2id']:
                self.id_mapping['user2id'][user] = len(self.id_mapping['id2user'])
                self.id_mapping['id2user'].append(user)

            raw_item_seq = []
            for item in items:
                if item not in self.id_mapping['item2id']:
                    self.id_mapping['item2id'][item] = len(self.id_mapping['id2item'])
                    self.id_mapping['id2item'].append(item)
                raw_item_seq.append(item)

            self.all_item_seqs[user] = raw_item_seq

        return self.all_item_seqs, self.id_mapping

    def _process_reviews(self, input_path: str, output_path: str) -> tuple[dict, dict]:
        seq_file = os.path.join(output_path, 'all_item_seqs.json')
        id_mapping_file = os.path.join(output_path, 'id_mapping.json')
        stats_file = os.path.join(output_path, 'review_stats.json')

        if os.path.exists(seq_file) and os.path.exists(id_mapping_file) and os.path.exists(stats_file):
            self.log('[DATASET] Reviews have been processed (loading cache)...')
            with open(seq_file, 'r', encoding='utf-8') as f:
                all_item_seqs = json.load(f)
            with open(id_mapping_file, 'r', encoding='utf-8') as f:
                id_mapping = json.load(f)
            with open(stats_file, 'r', encoding='utf-8') as f:
                review_stats = json.load(f)
            self.log(f'[DATASET] Review stats: {json.dumps(review_stats, ensure_ascii=False)}')

            return all_item_seqs, id_mapping

        self.log('[DATASET] Processing reviews...')

        reviews = self._load_reviews(input_path)

        raw_user_num = len({u for u, _, _ in reviews})
        raw_item_num = len({i for _, i, _ in reviews})
        raw_inter_num = len(reviews)

        self.log(
            f'[DATASET] Raw review stats: '
            f'{raw_inter_num} interactions, {raw_user_num} users, {raw_item_num} items'
        )

        if self.use_5_core:
            reviews = self._apply_k_core(reviews, k=self.core_k)

        item_seqs = self._get_item_seqs(reviews)
        all_item_seqs, id_mapping = self._remap_ids(item_seqs)

        final_user_num = len(id_mapping['user2id'])-1
        final_item_num = len(id_mapping['item2id'])-1
        final_inter_num = sum(len(seq) for seq in all_item_seqs.values())

        review_stats = {
            'use_5_core': self.use_5_core,
            'core_k': self.core_k,
            'raw_interactions': raw_inter_num,
            'raw_users': raw_user_num,
            'raw_items': raw_item_num,
            'final_interactions': final_inter_num,
            'final_users': final_user_num,
            'final_items': final_item_num,
        }

        self.log(f'[DATASET] Saving review mappings...')
        with open(seq_file, 'w', encoding='utf-8') as f:
            json.dump(all_item_seqs, f, indent=4, ensure_ascii=False)
        with open(id_mapping_file, 'w', encoding='utf-8') as f:
            json.dump(id_mapping, f, indent=4, ensure_ascii=False)
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(review_stats, f, indent=4, ensure_ascii=False)

        self.log(f'[DATASET] Final review stats: {json.dumps(review_stats, ensure_ascii=False)}')
        return all_item_seqs, id_mapping


    def _load_metadata(self, path: str, item2id: dict) -> dict:
        """
        加载并过滤 metadata,只保留"最终进入训练物品集合"的 item.
        """
        self.log('[DATASET] Loading metadata (2023 format)...')

        data = {}
        item_asins = set(item2id) - {'[PAD]'}
        total_items = sum(1 for _ in self._parse_gz(path))

        for info in tqdm(self._parse_gz(path), total=total_items, desc='Loading metadata', unit='item'):
            # 2023 meta 文件中没有 asin,只有 parent_asin
            parent_asin = info.get('parent_asin', None)
            if parent_asin is None:
                continue

            # 只保留进入训练集合的 item
            if parent_asin not in item_asins:
                continue

            data[parent_asin] = info
        missing_meta_count = len(item_asins) - len(data)
        self.log(f'[DATASET] Loaded metadata for {len(data)} / {len(item_asins)} training items')
        self.log(f'[DATASET] Items without metadata: {missing_meta_count}')
        return data


    def _sent_process(self, raw) -> str:
        """
        将不同类型的 metadata 字段转成可拼接文本.
        """
        if raw is None:
            return ""

        sentence = ""

        if isinstance(raw, (float, int, bool)):
            sentence = str(raw) + '.'

        elif isinstance(raw, dict):
            parts = []
            for k, v in raw.items():
                if v in [None, "", [], {}]:
                    continue
                k_clean = clean_text(str(k)).strip()
                v_clean = clean_text(str(v)).strip()
                if k_clean and v_clean:
                    parts.append(f'{k_clean}: {v_clean}')
            sentence = '. '.join(parts)
            if sentence and not sentence.endswith('.'):
                sentence += '.'

        elif isinstance(raw, list):
            if len(raw) == 0:
                sentence = ""
            elif isinstance(raw[0], list):
                parts = []
                for sub in raw:
                    for v in sub:
                        cur = clean_text(str(v)).strip()
                        if cur:
                            parts.append(cur)
                sentence = ', '.join(parts)
                if sentence and not sentence.endswith('.'):
                    sentence += '.'
            elif isinstance(raw[0], dict):
                parts = []
                for d in raw:
                    if not isinstance(d, dict):
                        continue
                    cur_parts = []
                    for k, v in d.items():
                        if v in [None, "", [], {}]:
                            continue
                        k_clean = clean_text(str(k)).strip()
                        v_clean = clean_text(str(v)).strip()
                        if k_clean and v_clean:
                            cur_parts.append(f'{k_clean}: {v_clean}')
                    if cur_parts:
                        parts.append(', '.join(cur_parts))
                sentence = '. '.join(parts)
                if sentence and not sentence.endswith('.'):
                    sentence += '.'
            else:
                parts = []
                for v in raw:
                    cur = clean_text(str(v)).strip()
                    if cur:
                        parts.append(cur)
                sentence = '. '.join(parts)
                if sentence and not sentence.endswith('.'):
                    sentence += '.'

        else:
            sentence = clean_text(str(raw)).strip()
            if sentence and not sentence.endswith('.'):
                sentence += '.'

        if not sentence:
            return ""
        return sentence + ' '

    def _extract_meta_sentences(self, metadata: dict) -> dict:
        """
        依据 Amazon 2023 的 metadata 字段构造文本.
        """
        self.log('[DATASET] Extracting meta sentences (2023 fields)...')

        item2meta = {}

        for item, meta in tqdm(metadata.items(), desc='Extracting meta sentences', unit='item'):
            lines = []

            if meta.get('title') not in [None, "", [], {}]:
                lines.append('[Title]:')
                lines.append(self._sent_process(meta['title']).strip() + '\n')

            if meta.get('features') not in [None, "", [], {}]:
                lines.append('[Features]:')
                lines.append(self._sent_process(meta['features']).strip() + '\n')

            if meta.get('categories') not in [None, "", [], {}]:
                lines.append('[Categories]:')
                lines.append(self._sent_process(meta['categories']).strip() + '\n')

            if meta.get('details') not in [None, "", [], {}]:
                lines.append('[Details]:')
                lines.append(self._sent_process(meta['details']).strip() + '\n')


            meta_sentence = '  '.join(lines)
            item2meta[item] = meta_sentence

        return item2meta

    def _log_meta_missing_stats(self, item2allmeta: dict, output_path: str):
        self.log('[DATASET] Calculating metadata missing statistics for training items...')

        tracked_fields = [
            'main_category', 'title', 'average_rating', 'rating_number',
            'features', 'description', 'price', 'images', 'videos',
            'store', 'categories', 'details', 'bought_together'
        ]

        training_items = set(self.item2id) - {'[PAD]'}
        total_items = len(training_items)
        with_meta = len(training_items.intersection(item2allmeta))

        stats = {
            'total_training_items': total_items,
            'items_with_meta': with_meta,
            'items_without_meta': total_items - with_meta,
            'fields': {}
        }

        def is_missing(v):
            return v is None or v == "" or v == [] or v == {}

        self.log('[DATASET] Metadata missing stats:')
        for field in tracked_fields:
            missing_count = 0

            for item in training_items:
                meta = item2allmeta.get(item)
                if meta is None:
                    missing_count += 1
                    continue

                if field not in meta:
                    missing_count += 1
                    continue

                value = meta[field]
                if is_missing(value):
                    missing_count += 1

            missing_ratio = missing_count / total_items if total_items > 0 else 0.0
            stats['fields'][field] = {
                'missing_count': missing_count,
                'missing_ratio': round(missing_ratio, 6)
            }

            self.log(
                f'  - {field}: missing_count={missing_count}, '
                f'missing_ratio={missing_ratio:.6f}'
            )

        stats_file = os.path.join(output_path, 'metadata_missing_stats.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=4, ensure_ascii=False)

    def _process_meta(self, input_path: str, output_path: str) -> tuple[dict, dict]:
        meta_file = os.path.join(output_path, 'metadata.coretext.json')
        allmeta_file = os.path.join(output_path, 'metadata.allmeta.json')

        # 缓存存在时直接加载,但缺失统计仍然每次重新记录
        if os.path.exists(meta_file) and os.path.exists(allmeta_file):
            self.log('[DATASET] Metadata has been processed (loading cache)...')

            with open(meta_file, 'r', encoding='utf-8') as f:
                item2meta = json.load(f)
            with open(allmeta_file, 'r', encoding='utf-8') as f:
                item2allmeta = json.load(f)

            # 每次运行都重新计算并 log
            self._log_meta_missing_stats(item2allmeta, output_path)

            return item2meta, item2allmeta

        self.log('[DATASET] Loading metadata from raw file...')
        # 如果有些物品缺少parent_asin是不包含在里面的
        item2allmeta = self._load_metadata(
            path=input_path,
            item2id=self.item2id
        )

        item2meta = self._extract_meta_sentences(metadata=item2allmeta)

        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(item2meta, f, indent=4, ensure_ascii=False)
        with open(allmeta_file, 'w', encoding='utf-8') as f:
            json.dump(item2allmeta, f, indent=4, ensure_ascii=False)

        # 每次处理完成后记录缺失统计
        self._log_meta_missing_stats(item2allmeta, output_path)

        return item2meta, item2allmeta



    def _download_and_process_raw(self):
        """
        下载并处理 Amazon Reviews 2023 数据集.

        流程:
        1. 下载 reviews + meta 原始文件(jsonl.gz)
        2. reviews:
           - 解析 user_id / asin / timestamp
           - 可选 5-core
           - 生成用户交互序列与 id mapping
        3. metadata:
           - 只保留最终训练物品集合
           - 提取文本描述
           - 每次运行都统计属性缺失
        """
        raw_data_path = self.source_raw_dir
        os.makedirs(raw_data_path, exist_ok=True)

        with self.accelerator.main_process_first():
            reviews_localpath = self._download_raw(
                path=raw_data_path,
                file_type='reviews'
            )
            meta_localpath = self._download_raw(
                path=raw_data_path,
                file_type='meta'
            )

        random.seed(12345)

        processed_data_path = self.processed_dir
        os.makedirs(processed_data_path, exist_ok=True)

        self.all_item_seqs, self.id_mapping = self._process_reviews(
            input_path=reviews_localpath,
            output_path=processed_data_path
        )

        self.item2meta, self.item2allmeta = self._process_meta(
            input_path=meta_localpath,
            output_path=processed_data_path
        )
