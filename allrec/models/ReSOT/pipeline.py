from allrec.pipeline import Pipeline


class ReSOT_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category, checkpoint_path=None, config_dict=None):
        if dataset_name not in ("AmazonReviews2014", "AmazonReviews2018", "MicroLens"):
            raise ValueError(
                f"ReSOT 需要文本和图片，仅支持 AmazonReviews2014、AmazonReviews2018 和 MicroLens，"
                f"当前数据集为 {dataset_name}。"
            )
        if (config_dict or {}).get("modality", "multimodal") != "multimodal":
            raise ValueError("ReSOT 仅支持 modality=multimodal。")
        super().__init__(model_name, dataset_name, category, checkpoint_path, config_dict)
