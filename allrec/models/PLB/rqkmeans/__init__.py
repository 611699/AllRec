from .quantizer import RQ_Kmeans


def generate_codes(config, embeddings, train_mask, levels, sem_ids_path, log):
    quantizer = RQ_Kmeans(
        config=config,
        codebook_size_list=[config["codebook_size"]] * levels,
        max_iter=config["train_RQ_KMeans_max_iter"],
        random_state=config["train_RQ_KMeans_random_state"],
        n_init=config["train_RQ_KMeans_n_init"],
    )
    quantizer.fit(embeddings[train_mask])
    return quantizer.generate(embeddings)
