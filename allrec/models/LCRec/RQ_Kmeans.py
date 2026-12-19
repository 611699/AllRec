from sklearn.cluster import KMeans
import numpy as np

from logging import getLogger
class RQ_Kmeans:
    """
    Residual KMeans (逐层残差量化, 不拼接,不归一化)
    """

    def __init__(self,
                 config,
                 codebook_size_list,
                 max_iter=50,
                 random_state=999,
                 n_init=3):
        self.config = config
        self.codebook_size_list = codebook_size_list  # e.g. [256, 256, 256]
        self.num_layers = len(codebook_size_list)
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_init = n_init
        self.kmeans_models: list[KMeans] = []  # 保存每层的 KMeans 模型
        self.logger = getLogger()

   
    def fit(self, train_embeddings):
        # 直接把 Dataset 里的 Tensor 转成 Numpy,一次性处理
        # 78,772 条数据在这里处理非常轻松
        current_data = train_embeddings.astype(np.float32).copy()
        
        self.log(f"Start Residual KMeans training on {current_data.shape[0]} samples...")

        for layer_idx, num_clusters in enumerate(self.codebook_size_list):
            self.log(f"Training layer {layer_idx+1}/{self.num_layers}, K={num_clusters}")

            kmeans_model = KMeans(
                n_clusters=num_clusters,
                max_iter=self.max_iter,
                n_init=self.n_init,
                random_state=self.random_state,
                tol=1e-7,
                verbose=1
            )
            self.log(f"KMeans model initialized: {kmeans_model}, layer {layer_idx+1}/{self.num_layers}, K={num_clusters}")
            
            # 全量训练:这一步对 8 万条数据非常快
            kmeans_model.fit(current_data)
            self.log(f"KMeans model trained: {kmeans_model}, layer {layer_idx+1}/{self.num_layers}, K={num_clusters}")
            self.kmeans_models.append(kmeans_model)

            # 核心优化:利用训练好的 labels_ 直接更新残差,进入下一层
            # 这样不需要重新 predict,速度极快
            centers = kmeans_model.cluster_centers_[kmeans_model.labels_]
            current_data -= centers 

        print("Residual KMeans training finished.")


    def generate(self, all_embeddings):
        """
        输入 Dataset -> 逐层残差量化
        返回:
            all_cluster_indices: (N, L) 每层的聚类索引,即 Semantic IDs
        """
        # 直接获取全量数据 (N, D)
        current_data = all_embeddings.astype(np.float32).copy()
        N = current_data.shape[0]
        L = len(self.kmeans_models)
        
        # 预分配空间 (N, L),避免在循环中不断 append 和 stack
        all_indices = np.zeros((N, L), dtype=np.int64)

        self.log(f"Generating semantic IDs for {N} samples...")

        # 逐层量化
        for layer_idx, kmeans_model in enumerate(self.kmeans_models):
            # 1. 预测当前残差所属的类
            # predict 内部已经优化,在大规模数据上表现很好
            cluster_indices = kmeans_model.predict(current_data)
            
            # 2. 存入结果矩阵
            all_indices[:, layer_idx] = cluster_indices
            
            # 3. 更新残差:当前数据 - 对应的聚类中心
            # 这一步是为了让下一层处理上一层"没学好"的部分
            centers = kmeans_model.cluster_centers_[cluster_indices]
            current_data -= centers
        # [N, L]
        return all_indices


    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)
