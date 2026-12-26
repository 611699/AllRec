import os
from logging import getLogger
from datasets import Dataset  # HuggingFace Datasets 库,用于快速构造 Dataset 对象


class DatasetCachePaths:
    """同类别共享原始文件，按预处理方案隔离 ID 映射及其派生数据。"""

    def __init__(self, cache_root, dataset_name, category, variant=None):
        self.dataset_root = os.path.join(cache_root, dataset_name, category)
        self.source_raw_dir = os.path.join(self.dataset_root, "raw")
        self.cache_dir = os.path.join(self.dataset_root, variant) if variant else self.dataset_root
        self.processed_dir = os.path.join(self.cache_dir, "processed")
        self.images_dir = os.path.join(self.cache_dir, "raw", "images")


class AbstractDataset:
    """
    项目内顺序推荐数据集的统一抽象层.

    关键约定:
        all_item_seqs: dict[raw_user_id, list[raw_item_id]]. 每个用户对应按时间升序排列的交互序列.
        id_mapping["item2id"] 与 id_mapping["user2id"] 都保留 0 给 [PAD].
        split() 返回的每个 HuggingFace Dataset 样本至少包含:
            - user: 原始用户 id.
            - item_seq: 原始 item 序列.
    """
    def __init__(self, config: dict):
        self.config = config
        # HuggingFace Accelerator, 用于分布式训练日志和同步.
        self.accelerator = self.config['accelerator']
        self.logger = getLogger()                      # 日志记录器.
        # 存储每个用户的原始 item 序列: {raw_user_id: [raw_item_id1, raw_item_id2, ...]}.
        self.all_item_seqs = {}

        # ID 映射表. 0 统一预留给 [PAD].
        self.id_mapping = {
            'user2id': {'[PAD]': 0},   # raw user id -> int id.
            'item2id': {'[PAD]': 0},   # raw item id -> int id.
            'id2user': ['[PAD]'],      # int id -> raw user id.
            'id2item': ['[PAD]']       # int id -> raw item id.
        }

        # 物品元数据相关字段由具体数据集子类填充.
        self.item2meta = None
        self.item2imgUrl = None  # {raw_item_id: image_url}.
        self.item2allmeta = None # {raw_item_id: full_meta_dict}.

        # 数据切分缓存, 第一次 split() 后生成.
        self.split_data = None
        self.cache_dir = None  # 数据缓存目录, 由子类设置.

    def _set_cache_dirs(self, dataset_name, category, variant=None):
        paths = DatasetCachePaths(self.config["cache_dir"], dataset_name, category, variant)
        self.dataset_root = paths.dataset_root
        self.source_raw_dir = paths.source_raw_dir
        self.cache_dir = paths.cache_dir
        self.processed_dir = paths.processed_dir
        self.images_dir = paths.images_dir

    def preprocessing_args(self):
        """独立预训练命令必须复用当前数据集的过滤参数。"""
        keys = ("filter_option", "5_core_filter", "pair", "min_user_interactions", "min_rating")
        return [f"--{key}={self.config[key]}" for key in keys if key in self.config]

    def __str__(self) -> str:
        return f'[Dataset] {self.__class__.__name__}\n' \
                f'\tNumber of users: {self.n_users-1}\n' \
                f'\tNumber of items: {self.n_items-1}\n' \
                f'\tNumber of interactions: {self.n_interactions}\n' \
                f'\tAverage item sequence length: {self.avg_item_seq_len}'

    @property
    def n_users(self):
        """
        返回用户总数, 包含 [PAD] 用户位.
        """
        return len(self.user2id)

    @property
    def n_items(self):
        """
        返回 item 总数, 包含 [PAD] item 位.
        """
        return len(self.item2id)

    @property
    def n_interactions(self):
        """
        返回总交互数, 不包含 [PAD].
        """
        n_inters = 0
        for user in self.all_item_seqs:
            n_inters += len(self.all_item_seqs[user])
        return n_inters

    @property
    def avg_item_seq_len(self):
        """
        返回每个真实用户的平均交互序列长度.
        """
        return self.n_interactions / (self.n_users-1)

    @property
    def user2id(self):
        """
        返回 raw user id -> int id 的映射.
        """
        return self.id_mapping['user2id']

    @property
    def item2id(self):
        """
        返回 raw item id -> int id 的映射.
        """
        return self.id_mapping['item2id']

    def _download_and_process_raw(self):
        """
        抽象接口. 下载并处理原始数据, 由具体数据集子类实现.
        """
        raise NotImplementedError('This method should be implemented in the subclass')

    def _leave_one_out(self):
        """
        使用 Leave-One-Out 方式划分数据集.

        规则:
            - test: 保留完整交互序列.
            - val: 去掉最后 1 个 item, 作为验证输入序列.
            - train: 去掉最后 2 个 item, 作为训练输入序列.

        返回:
            dict: {"train": Dataset, "val": Dataset, "test": Dataset}.
                每个 Dataset 至少包含:
                    - user: 用户 id 列表.
                    - item_seq: 对应的原始 item 序列列表.
        """
        # 初始化 train, val, test 三个切分的样本容器.
        datasets = {'train': {'user': [], 'item_seq': []},
                    'val': {'user': [], 'item_seq': []},
                    'test': {'user': [], 'item_seq': []}
                    }

        # 遍历每个用户的交互序列并按规则切分.
        for user in self.all_item_seqs:
            # 1. 测试集使用完整交互序列.
            if len(self.all_item_seqs[user]) > 1:
                datasets['test']['user'].append(user)
                datasets['test']['item_seq'].append(self.all_item_seqs[user])
            
            # 2. 验证集去掉最后一个 item.
            if len(self.all_item_seqs[user]) > 2:
                datasets['val']['user'].append(user)
                datasets['val']['item_seq'].append(self.all_item_seqs[user][:-1])
                
            # 3. 训练集去掉最后两个 item.
            if len(self.all_item_seqs[user]) > 3:
                datasets['train']['user'].append(user)
                datasets['train']['item_seq'].append(self.all_item_seqs[user][:-2])

        # 转成 HuggingFace Dataset, 便于后续 map 和 DataLoader 使用.
        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        self.log(f"Leave-One-Out split done. "
                 f"#train: {len(datasets['train']):>8}, "
                 f"#val: {len(datasets['val']):>8}, "
                 f"#test: {len(datasets['test']):>8}")
        return datasets


    def split(self):
        """
        根据配置中的 split 策略划分数据集.

        返回:
            dict: {"train": Dataset, "val": Dataset, "test": Dataset}.
        """
        # 如果已经切分过, 直接返回缓存结果.
        if self.split_data is not None:
            return self.split_data

        # 读取当前配置的切分策略.
        split_strategy = self.config['split']

        # 当前实现支持 leave_one_out 和其兼容别名.
        if split_strategy in ['leave_one_out', 'last_out_out']:
            datasets = self._leave_one_out()
        else:
            raise NotImplementedError(
                f'Split strategy [{split_strategy}] not implemented.')

        # 缓存切分结果, 避免重复计算.
        self.split_data = datasets
        return self.split_data


    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)
