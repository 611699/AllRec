from allrec.pipeline import Pipeline


class BLOGER_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category, checkpoint_path=None, config_dict=None):
        if (config_dict or {}).get("modality", "text") != "text":
            raise ValueError("BLOGER 使用文本特征，请设置 modality=text。")
        super().__init__(model_name, dataset_name, category, checkpoint_path, config_dict)
