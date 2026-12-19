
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


class AmazonReviews2018(AbstractDataset):
    """
    Amazon Reviews 2018 数据集封装类.

    负责按类别下载 reviews 与 meta 文件, 并构造用户交互序列与物品属性映射.
    """

    def __init__(self, config: dict):
        """
        使用配置初始化数据集,进行类别映射,并准备下载和处理数据.

        参数:
            config (dict): 包含数据集的配置项,如缓存目录和数据集类别.
        """
        super(AmazonReviews2018, self).__init__(config)
        # 类别映射字典, 下载时使用相应的值,缓存时使用原来的键
        
        self.category_mapping_dict = {
            'Beauty': 'All_Beauty',
            'Sports_and_Outdoors': 'Sports_and_Outdoors',
            'Toys_and_Games': 'Toys_and_Games',
            'Industrial_and_Scientific': 'Industrial_and_Scientific',
            'Musical_Instruments': 'Musical_Instruments',
            'Cell_Phones_and_Accessories':"Cell_Phones_and_Accessories",
            'Movies_and_TV': 'Movies_and_TV',
            'Digital_Music': 'Digital_Music'
        }

        self.category_reviews_5_core_url_map = {
        'Beauty': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/All_Beauty_5.json.gz',
        'Sports_and_Outdoors': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Sports_and_Outdoors_5.json.gz',
        'Toys_and_Games': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Toys_and_Games_5.json.gz',
        'Industrial_and_Scientific': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Industrial_and_Scientific_5.json.gz',
        'Musical_Instruments': "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Musical_Instruments_5.json.gz",
        "Cell_Phones_and_Accessories": "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Cell_Phones_and_Accessories_5.json.gz",
        "Movies_and_TV": "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Movies_and_TV_5.json.gz",
        "Digital_Music": "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Digital_Music_5.json.gz"
        }

        self.category_reviews_all_url_map = {
        'Beauty':                      'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/All_Beauty.json.gz',
        'Sports_and_Outdoors':         'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Sports_and_Outdoors.json.gz',
        'Toys_and_Games':              'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Toys_and_Games.json.gz',
        'Industrial_and_Scientific':   'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Industrial_and_Scientific.json.gz',
        'Musical_Instruments':         "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Musical_Instruments.json.gz",
        "Cell_Phones_and_Accessories": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Cell_Phones_and_Accessories.json.gz",
        "Movies_and_TV":               "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Movies_and_TV.json.gz",
        "Digital_Music":               "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Digital_Music.json.gz"
        }

        self.category_meta_url_map = {
        'Beauty':                      'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_All_Beauty.json.gz',
        'Sports_and_Outdoors':         'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Sports_and_Outdoors.json.gz',
        'Toys_and_Games':              'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Toys_and_Games.json.gz',
        'Industrial_and_Scientific':   'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Industrial_and_Scientific.json.gz',
        'Musical_Instruments':         "https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles2/meta_Musical_Instruments.json.gz",
        "Cell_Phones_and_Accessories": "https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles2/meta_Cell_Phones_and_Accessories.json.gz",
        "Movies_and_TV":               "https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles2/meta_Movies_and_TV.json.gz",
        "Digital_Music":               "https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles2/meta_Digital_Music.json.gz"
        }
        self.category = config['category']
        self._check_available_category()

        self.log(f'[DATASET] Amazon Reviews 2018 for category: {self.category}')
        if config['filter_option']=='only_user_with_5core':
            self.log(f'[DATASET] Only filter user with 5core')
            self.cache_dir = os.path.join(config['cache_dir'], 'AmazonReviews2018', 'only_user_with_5core',self.category)
        elif config['filter_option']=='not_filter':
            self.cache_dir = os.path.join(config['cache_dir'], 'AmazonReviews2018', 'no_filter',self.category)
        elif config['filter_option']=='user_and_item_with_5core':
            self.cache_dir = os.path.join(config['cache_dir'], 'AmazonReviews2018', 'user_and_item_with_5core',self.category)
        else:
            raise ValueError(f'Invalid filter option: {config["filter_option"]}')

        self._download_and_process_raw()
        
    def _check_available_category(self):
        available_categories = list(self.category_reviews_5_core_url_map.keys())
        assert self.category in available_categories, \
            f'Category "{self.category}" not available. Available categories: {available_categories}'

    def _download_raw(self, path: str, file_type: str = 'reviews') -> str:
        """
        根据类别下载 `reviews` 或 `meta` 数据.

        参数:
            path (str): 保存下载数据的目录路径.
            type (str): 数据类型,可以是 'reviews' 或 'meta'.

        返回:
            str: 下载的文件路径.
        """
        # 选择正确的 URL
        if file_type == 'reviews':
            if self.config['filter_option']=='not_filter' or self.config['filter_option']=='only_user_with_5core':
                url = self.category_reviews_all_url_map[self.category]
            else:
                url = self.category_reviews_5_core_url_map[self.category]
        elif file_type == 'meta':
            url = self.category_meta_url_map[self.category]
        else:
            raise ValueError(f'Invalid type: {file_type}')

        # 从 URL 提取文件名(例如:reviews_Books_5.json.gz)
        base_name = os.path.basename(url)

        # 拼接本地文件路径
        local_filepath = os.path.join(path, base_name)

        # 如果文件不存在,则下载
        if not os.path.exists(local_filepath):
            download_file(url, local_filepath)

        return local_filepath

    def _parse_gz(self, path: str):
        """
        解析 `.gz` 压缩的 Amazon 评论文件,每次返回一行对应的 Python 字典对象.

        参数:
            path (str): `.json.gz` 文件的路径.

        返回:
            object: 每一行解析出来的字典对象.
        """
        # 1. 打开 gzip 压缩文件,模式 'r' 表示读二进制
        g = gzip.open(path, 'r')

        # 2. 逐行读取文件(每一行是一个 JSON-like 字符串)
        for l in g:
            # 原始数据里,布尔值是小写 true/false(JSON 标准)
            # Python 里必须是 True/False,所以替换一下
            l = l.replace(b'true', b'True').replace(b'false', b'False')

            # 3. 用 eval 把字符串转成 Python 对象(通常是 dict)
            yield eval(l)

    def _load_reviews(self, path: str) -> list:
        """
        从指定路径的评论文件中加载用户-商品交互数据.

        参数:
            path (str): 评论文件的路径.

        返回:
            list: 包含用户,商品和时间戳的元组列表.
        """
        self.log('[DATASET] Loading reviews...')

        reviews = []
        total_reviews = sum(1 for _ in self._parse_gz(path))  # 计算总行数

        # 加入进度条
        for inter in tqdm(self._parse_gz(path), total=total_reviews, desc="Loading reviews", unit="review"):
            user = inter['reviewerID']
            item = inter['asin']
            time = inter['unixReviewTime']
            reviews.append((user, item, int(time)))

        return reviews

    def _get_item_seqs(self, reviews: list[tuple]) -> dict:
        """
        根据用户分组,并按时间排序,生成用户的物品交互序列.

        参数:
            reviews (list[tuple]): 用户交互三元组列表
                                [(user, item, time), ...]

        返回:
            dict: {user: [item1, item2, ...]}  # 按时间顺序排列
        """

        # 1. 用 defaultdict(list) 存放每个用户的交互记录
        item_seqs = defaultdict(list)

        # 2. 遍历所有 (user, item, time)
        for data in reviews:
            user, item, time = data
            # 把 (item, time) 添加到该用户的列表里
            item_seqs[user].append((item, time))

        # 3. 对每个用户的交互记录,按照时间戳升序排序
        for user, item_time in item_seqs.items():
            item_time.sort(key=lambda x: x[1])   # 按 time 排序
            # 只保留 item 顺序,去掉时间戳
            item_seqs[user] = [item for item, _ in item_time]

        # 4. 返回 {user → item序列}
        return item_seqs

    def _remap_ids(self, item_seqs: dict) -> tuple[dict, dict]:
        """
        将用户和商品的 ID 映射为整数 ID,并更新用户的商品交互序列.

        参数:
            item_seqs (dict): 用户与商品交互的字典.

        返回:
            tuple: 包含映射后的商品交互序列和 ID 映射字典的元组.
        """
        self.log('[DATASET] Remapping user and item IDs...')

        # 遍历所有用户及其交互物品序列
        for user, items in item_seqs.items():

            # 如果这个用户还没分配过 ID,就新建一个
            if user not in self.id_mapping['user2id']:
                self.id_mapping['user2id'][user] = len(self.id_mapping['id2user'])
                self.id_mapping['id2user'].append(user)
            iids = []  # 存储该用户的物品序列(这里暂时还是 raw item id)

            # 遍历该用户的所有交互物品
            for item in items:
                # 如果物品还没有分配过 ID,就新建一个
                if item not in self.id_mapping['item2id']:
                    self.id_mapping['item2id'][item] = len(self.id_mapping['id2item'])
                    self.id_mapping['id2item'].append(item)
                # 保存物品 ID(这里 append 的还是原始 item,注意)
                iids.append(item)

            # 更新用户对应的物品序列
            self.all_item_seqs[user] = iids

        return self.all_item_seqs, self.id_mapping

    def _process_reviews(self, input_path: str, output_path: str) -> tuple[dict, dict]:
        """
        处理用户交互数据(reviews),并缓存结果.
        
        参数:
            input_path (str): 输入文件路径(.json.gz)
            output_path (str): 输出目录路径(保存 JSON 缓存)

        返回:
            all_item_seqs (dict): {user → [item1, item2, ...]} 用户交互序列
            id_mapping (dict): 用户 & 物品 ID 映射表
        """
        # -------------------- 1. 检查缓存 --------------------
        seq_file = os.path.join(output_path, 'all_item_seqs.json')
        id_mapping_file = os.path.join(output_path, 'id_mapping.json')

        # 如果缓存文件存在,就直接加载,不必重新处理
        if os.path.exists(seq_file) and os.path.exists(id_mapping_file):
            self.log('[DATASET] Reviews have been processed...')
            with open(seq_file, 'r') as f:
                all_item_seqs = json.load(f)
            with open(id_mapping_file, 'r') as f:
                id_mapping = json.load(f)
            return all_item_seqs, id_mapping

        # -------------------- 2. 重新处理 --------------------
        self.log('[DATASET] Processing reviews...')

        # (a) 加载 reviews → [(user, item, timestamp), ...]
        reviews = self._load_reviews(input_path)

        # (b) 转换成用户序列 {user: [item1, item2, ...]}(按时间排序)
        item_seqs = self._get_item_seqs(reviews)
        if self.config['filter_option']=='only_user_with_5core':
            item_seqs = self._only_filter_user_with_5core(item_seqs)

        all_item_seqs, id_mapping = self._remap_ids(item_seqs)

        self.log('[DATASET] Saving mapping data...')
        with open(seq_file, 'w') as f:
            json.dump(all_item_seqs, f, indent=4, ensure_ascii=False)  # 缩进 4 格,支持中文
        with open(id_mapping_file, 'w') as f:
            json.dump(id_mapping, f, indent=4, ensure_ascii=False)

        return all_item_seqs, id_mapping

    def _only_filter_user_with_5core(self, item_seqs: dict) -> dict:
        """
        过滤掉评论数少于 5 条的用户.

        参数:
            item_seqs (dict): 用户的物品交互序列 {user: [item1, item2, ...]}.

        返回:
            dict: 只包含评论数大于等于 5 的用户的物品交互序列.
        """
        # 统计每个用户的评论数,使用 tqdm 显示进度条
        user_review_count = {}
        for user, items in tqdm(item_seqs.items(), desc="Counting user reviews", unit="user"):
            user_review_count[user] = len(items)
        
        # 统计过滤前的用户和评论数量
        before_filter_user_count = len(item_seqs)
        before_filter_review_count = sum(len(items) for items in item_seqs.values())
        self.log(f'[DATASET] 过滤前: {before_filter_user_count} 个用户, {before_filter_review_count} 条评论')

        # 过滤掉评论数少于 5 条的用户,显示进度条
        filtered_item_seqs = {}
        for user, items in tqdm(item_seqs.items(), desc="Filtering users", unit="user"):
            if user_review_count[user] >= 5:
                filtered_item_seqs[user] = items
        
        # 统计过滤后的用户和评论数量
        after_filter_user_count = len(filtered_item_seqs)
        after_filter_review_count = sum(len(items) for items in filtered_item_seqs.values())
        self.log(f'[DATASET] 过滤后: {after_filter_user_count} 个用户, {after_filter_review_count} 条评论')

        return filtered_item_seqs
    def _load_metadata(
            self,
            path: str,        # meta 文件路径(meta_Category.json.gz)
            item2id: dict     # {原始 item → 映射后的 int ID},用来筛选哪些商品需要保留
        ) -> dict:
        """
        加载并过滤 metadata(商品元信息),去除不需要的字段(如main_cat, tech1, tech2, also_view).

        参数:
            path (str): 元数据文件路径(.json.gz)
            item2id (dict): 只保留出现在交互数据里的商品(asin → id)

        返回:
            dict: {asin → 元数据dict},只包含交互数据里出现过的物品,并去除不需要的字段
        """

        # 1. 日志提示
        self.log('[DATASET] Loading metadata...')

        # 2. 存放结果
        data = {}

        # 3. 取出所有交互数据里出现过的商品 asin
        item_asins = set(item2id.keys())

        # 4. 计算总行数用于进度条
        total_items = sum(1 for _ in self._parse_gz(path))  # 计算总行数

        # 5. 定义不需要的字段(省略的字段)
        fields_to_exclude = ['main_cat', 'tech1', 'tech2', 'also_view','also_buy','similar_item','fit','date']

        # 6. 使用 tqdm 显示进度条
        for info in tqdm(self._parse_gz(path), total=total_items, desc="Loading metadata", unit="item"):
            # 如果商品不在交互数据里,跳过
            if info['asin'] not in item_asins:
                continue

            # 7. 删除不需要的字段
            filtered_info = {key: value for key, value in info.items() if key not in fields_to_exclude}

            # 8. 存储过滤后的商品元数据
            data[info['asin']] = filtered_info

        # 9. 返回只包含交互过的商品的元数据
        return data


    def _sent_process(self, raw: str) -> str:
        """
        根据原始数据的类型,把 meta 字段内容转成一句文本.

        参数:
            raw (str | list | float): 原始输入,可以是数字,字符串,列表等

        返回:
            str: 清洗后的句子(带空格结尾,方便拼接)
        """
        sentence = ""

        # 1. 如果是 float 类型(例如价格)
        if isinstance(raw, float):
            sentence += str(raw)     # 转成字符串
            sentence += '.'          # 句尾加一个点号

        # 2. 如果是二维 list(例如 categories: [["Books", "Fiction", "Mystery"]])
        elif len(raw) > 0 and isinstance(raw[0], list):
            for v1 in raw:           # 遍历每个子 list
                for v in v1:         # 遍历里面的字符串
                    sentence += clean_text(v)[:-1]   # 清洗文本(去掉末尾符号)
                    sentence += ', '                 # 加上逗号分隔
            sentence = sentence[:-2]  # 去掉最后多余的 ", "
            sentence += '.'           # 加上句号

        # 3. 如果是一维 list(例如 feature: ["HD Display", "Long battery life"])
        elif isinstance(raw, list):
            for v1 in raw:
                sentence += clean_text(v1)           # 拼接清洗后的字符串

        # 4. 否则就是普通字符串
        else:
            sentence = clean_text(raw)

        # 5. 返回结果,结尾统一加空格,方便拼接多个字段
        return sentence + ' '

    def _extract_meta_sentences(self, metadata: dict) -> dict:
        """
        根据 metadata 抽取 item 的描述性文本.
        """
        self.log('[DATASET] Extracting meta sentences (with clear keywords)...')

        item2meta = {}

        # 加入进度条
        for item, meta in tqdm(metadata.items(), desc="Extracting meta sentences", unit="item"):
            lines = []

            if "title" in meta:
                lines.append("[Title]:")
                lines.append(self._sent_process(meta["title"]).strip() + "\n")

            if "price" in meta:
                lines.append("[Price]:")
                lines.append(self._sent_process(meta["price"]).strip() + "\n")

            if "brand" in meta:
                lines.append("[Brand]:")
                lines.append(self._sent_process(meta["brand"]).strip() + "\n")

            if "feature" in meta:
                lines.append("[Feature]:")
                lines.append(self._sent_process(meta["feature"]).strip() + "\n")

            if "category" in meta:
                lines.append("[Category]:")
                lines.append(self._sent_process(meta["category"]).strip() + "\n")
        
            meta_sentence = "  ".join(lines)
            item2meta[item] = meta_sentence

        return item2meta


    def _process_meta(
        self,
        input_path: str,     # meta 原始文件路径(meta_Category.json.gz)
        output_path: str     # 处理后的缓存目录
    ) -> Optional[dict]:
        # 定义缓存文件路径
        coretext_file = os.path.join(output_path, f'metadata.coretext.json')
        img_url_file = os.path.join(output_path, 'metadata.asin_img.json')
        allmeta_file = os.path.join(output_path, 'metadata.allmeta.json')  # 完整 metadata 缓存路径

        # ---------------- 2. 如果缓存存在,直接加载返回 ----------------
        if os.path.exists(coretext_file) and os.path.exists(img_url_file) and os.path.exists(allmeta_file):
            self.log('[DATASET] Metadata has been processed (loading cache)...')
            with open(coretext_file, 'r') as f:
                item2coretext = json.load(f)
            with open(img_url_file, "r") as f:
                item2imgUrl = json.load(f)
            with open(allmeta_file, "r") as f:
                item2allmeta = json.load(f)
            return item2coretext, item2imgUrl, item2allmeta

        # ---------------- 4. 加载原始元数据 ----------------
        # item2allmeta: {asin → 元数据 dict},只包含交互数据里出现过的物品
        self.log('[DATASET] Loading metadata from raw file...')
        item2allmeta = self._load_metadata(
            path=input_path,
            item2id=self.item2id
        )

        def _get_asin_img(item2allmeta, output_path):
            category2imgs = {}   
            all_imgs = []        

            stats = {
                "original_high_res": 0,
                "original_regular": 0,
                "original_legacy": 0,
                "filled_by_same_category": 0,
                "discarded_missing_img": 0 # 修改了统计名称,表达"舍弃"
            }

            def extract_raw_img(meta_dict):
                # 优先级:HighRes > Regular > Legacy
                hr = meta_dict.get("imageURLHighRes", [])
                if isinstance(hr, list) and len(hr) > 0: return hr[0], "high"
                
                rr = meta_dict.get("imageURL", [])
                if isinstance(rr, list) and len(rr) > 0: return rr[0], "reg"
                
                lu = meta_dict.get("imUrl", None)
                if lu: return lu, "legacy"
                
                return None, None

            # --- 第一遍:建立索引 ---
            for asin, meta in item2allmeta.items():
                im_url, img_type = extract_raw_img(meta)
                if im_url:
                    if img_type == "high": stats["original_high_res"] += 1
                    elif img_type == "reg": stats["original_regular"] += 1
                    elif img_type == "legacy": stats["original_legacy"] += 1
                    
                    all_imgs.append(im_url)
                    cat = meta.get("category", [])
                    if cat:
                        # 取全路径 tuple 作为 key
                        cat_key = tuple(cat[0]) if isinstance(cat[0], list) else tuple(cat)
                        category2imgs.setdefault(cat_key, []).append(im_url)

            # --- 第二遍:填充与过滤 ---
            filtered_meta = {}
            for asin, meta in item2allmeta.items():
                im_url, _ = extract_raw_img(meta)
                
                if not im_url:
                    # 尝试同类补全
                    cat = meta.get("category", [])
                    candidates = []
                    if cat:
                        cat_key = tuple(cat[0]) if isinstance(cat[0], list) else tuple(cat)
                        candidates = category2imgs.get(cat_key, [])
                    
                    if candidates:
                        im_url = random.choice(candidates)
                        stats["filled_by_same_category"] += 1
                    else:
                        # [关键]:这里彻底放弃,记录并跳过
                        stats["discarded_missing_img"] += 1
                        continue 

                filtered_meta[asin] = {"asin": asin, "imUrl": im_url}

            # 保存与返回
            filtered_meta = {asin: info["imUrl"] for asin, info in filtered_meta.items()}
            save_file = os.path.join(output_path, "metadata.asin_img.json")
            with open(save_file, "w", encoding="utf-8") as f:
                json.dump(filtered_meta, f, indent=4, ensure_ascii=False)
            self.log("-" * 30)
            self.log(f"📊 处理完成。最终保留商品数: {len(filtered_meta)}")
            self.log(f"  - 高清图: {stats['original_high_res']}")
            self.log(f"  - 普通图: {stats['original_regular']}")
            self.log(f"  - 同类补全: {stats['filled_by_same_category']}")
            self.log(f"  - 舍弃(完全无图): {stats['discarded_missing_img']}")
            self.log("-" * 30)
            return filtered_meta

        # 调用函数生成图片映射
        item2imgUrl = _get_asin_img(item2allmeta, output_path)

        # 拼接字段为自然语言描述
        item2coretext = self._extract_meta_sentences(metadata=item2allmeta)

        # ---------------- 7. 保存处理结果到文件 ----------------
        with open(coretext_file, 'w') as f:
            json.dump(item2coretext, f, indent=4, ensure_ascii=False)
        with open(img_url_file, "w") as f:
            json.dump(item2imgUrl, f, indent=4, ensure_ascii=False)
        with open(allmeta_file, "w") as f:
            json.dump(item2allmeta, f, indent=4, ensure_ascii=False)
        # ---------------- 8. 返回结果 ----------------
        return item2coretext, item2imgUrl, item2allmeta



    def _download_and_process_raw(self):
        """
        下载并处理 Amazon Reviews 2018 数据集的原始文件.

        流程:
        1. 下载 reviews + metadata 压缩文件(.json.gz)
        2. 解析 + 处理(生成用户交互序列 & 物品元数据)
        3. 缓存到 processed/ 下,下次直接加载

        返回:
            None
        """
        # ---------------- 1. 下载原始数据 ----------------
        # 原始数据保存路径: {cache_dir}/AmazonReviews2018/{category}/raw/
        raw_data_path = os.path.join(self.cache_dir, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)

        # 使用 accelerator 的 main_process_first() 确保在分布式 (DDP) 环境下
        # 只有主进程下载文件,其它进程等待,避免重复下载
        with self.accelerator.main_process_first():
            reviews_localpath = self._download_raw(
                path=raw_data_path,
                file_type='reviews'   # 用户交互数据
            )
            meta_localpath = self._download_raw(
                path=raw_data_path,
                file_type='meta'      # 商品元数据
            )

        # ---------------- 2. 设置随机种子 ----------------
        # 为了和 S3Rec 论文的预处理保持一致,固定 numpy 随机种子
        np.random.seed(12345)
        processed_data_path = os.path.join(self.cache_dir, 'processed')
        os.makedirs(processed_data_path, exist_ok=True)

        self.all_item_seqs, self.id_mapping = self._process_reviews(
            input_path=reviews_localpath,
            output_path=processed_data_path
        )
    
        self.item2meta, self.item2imgUrl, self.item2allmeta = self._process_meta(
            input_path=meta_localpath,
            output_path=processed_data_path
        )
