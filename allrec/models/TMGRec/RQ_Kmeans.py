# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Residual KMeans quantization for semantic item identifiers."""

from sklearn.cluster import KMeans
import numpy as np

from logging import getLogger
class RQ_Kmeans:
    """Residual KMeans without concatenation or additional feature normalization."""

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
        self.kmeans_models: list[KMeans] = []  # Store one fitted KMeans model per residual layer.
        self.logger = getLogger()


    def fit(self, train_embeddings):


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


            kmeans_model.fit(current_data)
            self.log(f"KMeans model trained: {kmeans_model}, layer {layer_idx+1}/{self.num_layers}, K={num_clusters}")
            self.kmeans_models.append(kmeans_model)

            # Use fitted assignments to subtract centers before the next residual layer.

            centers = kmeans_model.cluster_centers_[kmeans_model.labels_]
            current_data -= centers

        print("Residual KMeans training finished.")


    def generate(self, all_embeddings):
        """Return per-layer quantization assignments with shape [n_items, n_layers]."""

        current_data = all_embeddings.astype(np.float32).copy()
        N = current_data.shape[0]
        L = len(self.kmeans_models)

        # Allocate the complete item-by-codebook assignment matrix.
        all_indices = np.zeros((N, L), dtype=np.int64)

        self.log(f"Generating semantic IDs for {N} samples...")


        for layer_idx, kmeans_model in enumerate(self.kmeans_models):


            cluster_indices = kmeans_model.predict(current_data)


            all_indices[:, layer_idx] = cluster_indices

            # Subtract the selected center to obtain the next residual.

            centers = kmeans_model.cluster_centers_[cluster_indices]
            current_data -= centers
        # [N, L]
        return all_indices


    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)
