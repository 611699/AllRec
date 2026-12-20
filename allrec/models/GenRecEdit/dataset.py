"""Extend the shared AllRec Amazon 2023 loader for the GenRecEdit categories."""
from allrec.datasets.AmazonReviews2023.dataset import AmazonReviews2023 as AmazonBase


class AmazonReviews2023(AmazonBase):
    def _check_available_category(self):
        root = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw'
        for name in ('Video_Games', 'Software'):
            self.category_reviews_url_map[name] = f'{root}/review_categories/{name}.jsonl.gz'
            self.category_meta_url_map[name] = f'{root}/meta_categories/meta_{name}.jsonl.gz'
        super()._check_available_category()
