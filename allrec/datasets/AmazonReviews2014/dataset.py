import random
import os
import gzip
import json
from tqdm import tqdm
from collections import defaultdict
import numpy as np
from typing import Optional

from allrec.dataset import AbstractDataset
from allrec.utils import clean_text
from .download import download_category_file


class AmazonReviews2014(AbstractDataset):

    """
    Amazon Reviews 2014 数据集封装类

    参数:
        config (dict): 配置字典(包含 cache_dir, category, metadata 等)
    """
    def __init__(self, config: dict):
        # 调用父类 AbstractDataset 的构造函数,
        # 把 config 传递给基类进行通用初始化(例如 logger,accelerator 等)
        super(AmazonReviews2014, self).__init__(config)
        self.category = config['category']
        self._check_available_category()

        self.log(f'[DATASET] Amazon Reviews 2014 for category: {self.category}')

        self.cache_dir = os.path.join(config['cache_dir'], 'AmazonReviews2014', self.category)

        self._download_and_process_raw()

    def _check_available_category(self):
        available_categories = [
            'Books',
            'Electronics',
            'Movies_and_TV',
            'CDs_and_Vinyl',
            'Clothing_Shoes_and_Jewelry',
            'Home_and_Kitchen',
            'Kindle_Store',
            'Sports_and_Outdoors',
            'Cell_Phones_and_Accessories',
            'Health_and_Personal_Care',
            'Toys_and_Games',
            'Video_Games',
            'Tools_and_Home_Improvement',
            'Beauty',
            'Apps_for_Android',
            'Office_Products',
            'Pet_Supplies',
            'Automotive',
            'Grocery_and_Gourmet_Food',
            'Patio_Lawn_and_Garden',
            'Baby',
            'Digital_Music',
            'Musical_Instruments',
            'Amazon_Instant_Video'
        ]
        assert self.category in available_categories, \
            f'Category "{self.category}" not available. ' \
            f'Available categories: {available_categories}'

    def _download_raw(self, path: str, type: str = 'reviews') -> str:
        return download_category_file(
            category=self.category,
            data_type=type,
            directory=path,
            log=self.log,
        )


    def _parse_gz(self, path: str):
        """
        解析 .gz 压缩的 Amazon Reviews 文件,每次返回一行对应的 Python dict.

        参数:
            path (str): .json.gz 文件的路径

        生成:
            object: 每一行解析出来的字典对象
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
        从指定路径的 reviews 文件中加载交互数据.

        参数:
            path (str): .json.gz 文件路径(reviews_xxx_5.json.gz)

        返回:
            list: 三元组列表 [(user, item, timestamp), ...]
                - user: 用户 ID(reviewerID)
                - item: 商品 ID(ASIN)
                - timestamp: 交互时间(整数)
        """
        # 1. 日志提示正在加载 reviews
        self.log('[DATASET] Loading reviews...')

        # 2. 存放所有 (user, item, time) 的列表
        reviews = []

        # 3. 获取文件的总行数(_parse_gz 当前可迭代返回每一行)
        total_lines = sum(1 for _ in self._parse_gz(path))  # 获取总行数
        # 然后我们可以用 tqdm 来为这个循环添加进度条

        # 4. 调用 _parse_gz,逐行解析 .json.gz 文件,进度条包装
        for inter in tqdm(self._parse_gz(path), total=total_lines, desc="Loading reviews"):
            # 每一行 inter 是一个 dict,比如:
            # {
            #   'reviewerID': 'A2SUAM1J3GNN3B',
            #   'asin': '0000013714',
            #   'unixReviewTime': 1370131200,
            # }
            user = inter['reviewerID']      # 用户 ID
            item = inter['asin']            # 商品 ID(ASIN)
            time = inter['unixReviewTime']  # 时间戳(单位:秒)
            # 转换成三元组 (user, item, int(time)) 加入列表
            reviews.append((user, item, int(time)))
        
        # 5. 返回所有用户的交互列表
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
        将原始 user/item 的字符串 ID 映射为整数 ID.

        参数:
            item_seqs (dict): {user → [item1, item2, ...]} 用户交互序列(按时间排序)

        返回:
            all_item_seqs (dict): {user → [item1, item2, ...]} 
                                (这里还是原始 item 字符串,真正转 int 一般在 Dataset loader 时做)
            id_mapping (dict): ID 映射字典,包含:
                - user2id: {raw_user → new_id}
                - item2id: {raw_item → new_id}
                - id2user: [raw_user]  按索引顺序存储
                - id2item: [raw_item]  按索引顺序存储

        说明:
            - 新 ID 从 1 开始编号(0 预留给 [PAD])
            - 这样方便做 embedding lookup(index=0 可以填充)
        """
        self.log('[DATASET] Remapping user and item IDs...')

        # 遍历所有用户及其交互物品序列
        for user, items in item_seqs.items():

            # 如果这个用户还没分配过 ID,就新建一个
            if user not in self.id_mapping['user2id']:
                self.id_mapping['user2id'][user] = len(self.id_mapping['id2user'])
                self.id_mapping['id2user'].append(user)
            items_list = []  # 存储该用户的物品序列

            # 遍历该用户的所有交互物品
            for item in items:
                # 如果物品还没有分配过 ID,就新建一个
                if item not in self.id_mapping['item2id']:
                    self.id_mapping['item2id'][item] = len(self.id_mapping['id2item'])
                    self.id_mapping['id2item'].append(item)
                # 保存物品
                items_list.append(item)

            # 更新用户对应的物品序列
            self.all_item_seqs[user] = items_list

        return self.all_item_seqs, self.id_mapping


    def _process_reviews(
        self,
        input_path: str,   # 输入:原始 reviews 文件路径
        output_path: str   # 输出:处理后缓存数据保存目录
    ) -> tuple[dict, dict]:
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

        # (c) 重映射用户/物品 ID(字符串 → int 索引)
        # 调用 _remap_ids() 方法,将原始 user/item 的字符串 ID 转换为整数索引 ID.
        # 返回两个结果:
        #   1. all_item_seqs: dict
        #      - key: 原始用户 ID (string),例如 "A2SUAM1J3GNN3B"
        #      - val: 用户交互过的 item 序列 (list of string),保持时间顺序,例如 ["0000013714", "B00005N5PF", ...]
        #      ⚠ 注意:这里的 item 仍然是原始字符串 ID(ASIN),并不是整数 ID.
        #        真正转成整数 ID 需要用 id_mapping['item2id'] 在 DataLoader 阶段做.
        #
        #   2. id_mapping: dict
        #      - "user2id": { 原始用户ID → 新的 int ID },例如 {"[PAD]":0, "A2SUAM1J3GNN3B":1, "A1XYZ123ABC":2}
        #      - "item2id": { 原始商品ID → 新的 int ID },例如 {"[PAD]":0, "0000013714":1, "B00005N5PF":2}
        #      - "id2user": [ 新id → 原始用户ID ],例如 ["[PAD]", "A2SUAM1J3GNN3B", "A1XYZ123ABC"]
        #      - "id2item": [ 新id → 原始商品ID ],例如 ["[PAD]", "0000013714", "B00005N5PF", ...]
        #
        #   设计目的:
        #   - 0 号位统一保留给 [PAD],方便做序列 padding.
        #   - 后续 embedding lookup 时,可以直接用 int ID 索引 nn.Embedding.
        all_item_seqs, id_mapping = self._remap_ids(item_seqs)

        # -------------------- 3. 缓存结果 --------------------
        self.log('[DATASET] Saving mapping data...')
        with open(seq_file, 'w') as f:
            json.dump(all_item_seqs, f, indent=4, ensure_ascii=False)  # 缩进 4 格,支持中文
        with open(id_mapping_file, 'w') as f:
            json.dump(id_mapping, f, indent=4, ensure_ascii=False)

        # -------------------- 4. 返回结果 --------------------
        return all_item_seqs, id_mapping

    def _load_metadata(
            self,
            path: str,        # meta 文件路径(meta_Category.json.gz)
            item2id: dict     # {原始 item → 映射后的 int ID},用来筛选哪些商品需要保留
        ) -> dict:
        """
        加载并过滤 metadata(商品元信息).

        参数:
            path (str): 元数据文件路径(.json.gz)
            item2id (dict): 只保留出现在交互数据里的商品(asin → id)

        返回:
            dict: {asin → 元数据dict},只包含交互数据里出现过的物品
        """

        # 1. 日志提示
        self.log('[DATASET] Loading metadata...')

        # 2. 存放结果
        data = {}

        # 3. 取出所有交互数据里出现过的商品 asin
        item_asins = set(item2id.keys())

        # 4. 获取文件的总行数(_parse_gz 当前可迭代返回每一行)
        total_lines = sum(1 for _ in self._parse_gz(path))  # 获取总行数

        # 5. 遍历 meta 文件(逐行解析),并用 tqdm 显示进度条
        for info in tqdm(self._parse_gz(path), total=total_lines, desc="Loading metadata"):
            # info 是一个 dict,例如:
            # {
            #   "asin": "0000013714",
            #   "title": "The Best of... ",
            #   "price": 9.99,
            #   "brand": "Sony",
            #   "feature": [...],
            #   "description": "This is a..."
            # }

            # 如果商品不在交互数据里,跳过
            if info['asin'] not in item_asins:
                continue

            # 否则保留
            data[info['asin']] = info

        # 6. 返回只包含交互过的商品的元数据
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


    def _extract_meta_sentences(
        self,
        metadata: dict   # 输入:{asin → 元数据字典}
    ) -> dict:
        self.log('[DATASET] Extracting meta sentences (with clear keywords)...')

        item2meta = {}
        total_items = len(metadata)

        for item, meta in tqdm(metadata.items(), total=total_items, desc="Extracting meta sentences", unit="item"):
            lines = []

            if "title" in meta:
                lines.append("[Title]:")
                lines.append(self._sent_process(meta["title"]).strip()+"\n")

            if "price" in meta:
                lines.append("[Price]:")
                lines.append(self._sent_process(meta["price"]).strip()+"\n")

            if "brand" in meta:
                lines.append("[Brand]:")
                lines.append(self._sent_process(meta["brand"]).strip()+"\n")

            if "feature" in meta:
                lines.append("[Feature]:")
                lines.append(self._sent_process(meta["feature"]).strip()+"\n")

            if "categories" in meta:
                lines.append("[Categories]:")
                lines.append(self._sent_process(meta["categories"]).strip()+"\n")
                
            # 本来是有的
            # if "description" in meta:
            #     lines.append("[Description]:")
            #     lines.append(self._sent_process(meta["description"]).strip()+"\n")

            # 每个字段之间用换行分隔
            meta_sentence = "  ".join(lines)

            item2meta[item] = meta_sentence

        return item2meta


    def _process_meta(
        self,
        input_path: str,     # meta 原始文件路径(meta_Category.json.gz)
        output_path: str     # 处理后的缓存目录
    ) -> Optional[dict]:
        """
        处理商品元数据(metadata),根据配置参数 self.config['metadata'] 决定不同的处理方式.

        参数:
            input_path (str): 原始 meta 文件路径(.json.gz)
            output_path (str): 输出目录路径(保存处理后的 JSON)

        返回:
            tuple | None:
                - 如果 mode = "raw" → 返回 (item2meta, item2imgUrl, item2allmeta)
                    item2meta: {asin → 原始完整元数据 dict}
                    item2imgUrl: {asin → imUrl}
                    item2allmeta: {asin → 原始 meta dict}(和 item2meta 相同)

                - 如果 mode = "sentence" → 返回 (item2meta, item2imgUrl, item2allmeta)
                    item2meta: {asin → 拼接好的自然语言描述 str}
                    item2imgUrl: {asin → imUrl}
                    item2allmeta: {asin → 原始 meta dict}

                - 如果 mode = "none" → 返回 None
        """

        # 定义缓存文件路径
        coretext_file = os.path.join(output_path, f'metadata.coretext.json')
        asin_img_file = os.path.join(output_path, 'metadata.asin_img.json')
        allmeta_file = os.path.join(output_path, 'metadata.allmeta.json')  # 完整 metadata 缓存路径

        # ---------------- 2. 如果缓存存在,直接加载返回 ----------------
        if os.path.exists(coretext_file) and os.path.exists(asin_img_file) and os.path.exists(allmeta_file):
            self.log('[DATASET] Metadata has been processed (loading cache)...')
            with open(coretext_file, 'r') as f:
                item2coretext = json.load(f)
            with open(asin_img_file, "r") as f:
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

        # ---------------- 5. 生成 asin → imUrl 映射 ----------------
        def get_asin_img(item2allmeta, output_path):
            """
            处理并生成 {asin → imUrl} 映射,保证每个 asin 都有图片.
            - 缺失 imUrl 时,优先用相同类别的物品图片补上
            - 如果同类也没有,就跳过该 asin,统计缺失的 asin
            - 同时会保存多个文件:完整映射,缺失清单,缺失同类清单
            """
            category2imgs = {}   # {类别 → 图片URL列表}
            missing_imurl_asins = []  # 原本缺失 imUrl 的 asin
            missing_category_asins = []  # 缺少同类图片的 asin

            # 遍历所有 meta,收集图片URL
            for asin, meta in item2allmeta.items():
                im_url = meta.get("imUrl", None)
                categories = meta.get("categories", [])
                if im_url:
                    if categories:
                        cat_tuple = tuple(categories[0]) if isinstance(categories[0], list) else tuple(categories)
                        category2imgs.setdefault(cat_tuple, []).append(im_url)

            filtered_meta = {}         # {asin → {"asin": asin, "imUrl": xxx}}

            # 遍历物品,填补缺失的 imUrl
            for asin, meta in item2allmeta.items():
                im_url = meta.get("imUrl", None)
                categories = meta.get("categories", [])

                if not im_url:  # 缺失时处理
                    missing_imurl_asins.append(asin)
                    candidates = []
                    if categories:
                        cat_tuple = tuple(categories[0]) if isinstance(categories[0], list) else tuple(categories)
                        candidates = category2imgs.get(cat_tuple, [])
                    if candidates:
                        im_url = random.choice(candidates)  # 用同类补
                    else:
                        missing_category_asins.append(asin)  # 记录缺少同类图片的 asin
                if im_url:
                    filtered_meta[asin] = {"asin": asin, "imUrl": im_url}

            # 生成简化版 {asin → imUrl}
            item2imgUrl = {asin: meta["imUrl"] for asin, meta in filtered_meta.items()}

            # 保存到文件
            save_file = os.path.join(output_path, "metadata.asin_img.json")
            with open(save_file, "w", encoding="utf-8") as f:
                json.dump(filtered_meta, f, indent=4, ensure_ascii=False)

            print(f"✅ 已保存 {len(filtered_meta)} 条 asin+imUrl 到 {save_file}")
            print(f"⚠️ 其中 {len(missing_imurl_asins)} 条原本缺失 imUrl")
            print(f"   - {len(missing_imurl_asins) - len(missing_category_asins)} 条用同类补图")
            print(f"   - {len(missing_category_asins)} 条缺少同类图片")

            return item2imgUrl
            
        # 调用函数生成图片映射
        item2imgUrl = get_asin_img(item2allmeta, output_path)

        # 拼接字段为自然语言描述
        item2coretext = self._extract_meta_sentences(metadata=item2allmeta)

        # ---------------- 7. 保存处理结果到文件 ----------------
        with open(coretext_file, 'w') as f:
            json.dump(item2coretext, f, indent=4, ensure_ascii=False)
        with open(asin_img_file, "w") as f:
            json.dump(item2imgUrl, f, indent=4, ensure_ascii=False)
        with open(allmeta_file, "w") as f:
            json.dump(item2allmeta, f, indent=4, ensure_ascii=False)

        # ---------------- 8. 返回结果 ----------------
        return item2coretext, item2imgUrl, item2allmeta



    def _download_and_process_raw(self):
        """
        下载并处理 Amazon Reviews 2014 数据集的原始文件.

        流程:
        1. 下载 reviews + metadata 压缩文件(.json.gz)
        2. 解析 + 处理(生成用户交互序列 & 物品元数据)
        3. 缓存到 processed/ 下,下次直接加载

        返回:
            None
        """
        # ---------------- 1. 下载原始数据 ----------------
        # 原始数据保存路径: {cache_dir}/AmazonReviews2014/{category}/raw/
        raw_data_path = os.path.join(self.cache_dir, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)

        # 使用 accelerator 的 main_process_first() 确保在分布式 (DDP) 环境下
        # 只有主进程下载文件,其它进程等待,避免重复下载
        with self.accelerator.main_process_first():
            reviews_localpath = self._download_raw(
                path=raw_data_path,
                type='reviews'   # 用户交互数据
            )
            meta_localpath = self._download_raw(
                path=raw_data_path,
                type='meta'      # 商品元数据
            )

        # ---------------- 2. 设置随机种子 ----------------
        # 为了和 S3Rec 论文的预处理保持一致,固定 numpy 随机种子
        np.random.seed(12345)

        # ---------------- 3. 处理数据 ----------------
        # 处理后的文件路径: {cache_dir}/AmazonReviews2014/{category}/processed/
        processed_data_path = os.path.join(self.cache_dir, 'processed')
        os.makedirs(processed_data_path, exist_ok=True)

        # (a) 处理 reviews:生成用户交互序列 & ID 映射,并保存缓存文件
        # 返回两个对象:
        #
        # 1) self.all_item_seqs: dict
        #    用户的交互序列(按时间排序)
        #    {
        #        "<raw_user_id>": [<raw_item_asin>, <raw_item_asin2>, ...],
        #        "<raw_user_id2>": [...],
        #        ...
        #    }
        #    - key: 原始用户 ID (字符串,例如 "A2SUAM1J3GNN3B")
        #    - val: 该用户交互过的 item 序列 (list[str]),item 仍是原始 asin
        #
        # 2) self.id_mapping: dict
        #    用户和物品的 ID 映射表
        #    {
        #        "user2id": { "<raw_user_id>": <int_id>, ... },
        #        "item2id": { "<raw_item_asin>": <int_id>, ... },
        #        "id2user": [ "<pad>", "<raw_user_id1>", "<raw_user_id2>", ... ],
        #        "id2item": [ "<pad>", "<raw_item_asin1>", "<raw_item_asin2>", ... ]
        #    }
        #
        #    - user2id: 原始用户 ID → 整数 ID,从 1 开始编号
        #    - item2id: 原始商品 ID → 整数 ID,从 1 开始编号
        #    - id2user: 整数 ID → 原始用户 ID,索引 0 固定为 "[PAD]"
        #    - id2item: 整数 ID → 原始商品 ID,索引 0 固定为 "[PAD]"
        #
        self.all_item_seqs, self.id_mapping = self._process_reviews(
            input_path=reviews_localpath,
            output_path=processed_data_path
        )

        self.item2meta, self.item2imgUrl, self.item2allmeta = self._process_meta(
            input_path=meta_localpath,
            output_path=processed_data_path
        )
