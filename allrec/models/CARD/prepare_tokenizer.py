"""Build CARD cards and semantic IDs before distributed recommendation training.

Example: python -m allrec.models.CARD.prepare_tokenizer --category=Toys_and_Games
Uses the normal AllRec Pipeline initialization; does not run recommendation fit.
"""
import argparse
import os

from .prepare_collaborative import parse_overrides


def main(argv=None):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run CARD preparation in one process, then launch distributed main.py training")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["AmazonReviews2014"], default="AmazonReviews2014")
    parser.add_argument("--category", default="Toys_and_Games")
    args, additional = parser.parse_known_args(argv)
    overrides = parse_overrides(additional)
    overrides = {key: repr(value) if isinstance(value, str) else value for key, value in overrides.items()}
    from allrec.pipeline import Pipeline
    pipeline = Pipeline("CARD", args.dataset, args.category, config_dict=overrides)
    try:
        print(f"CARD semantic IDs ready: {pipeline.tokenizer.card_cache_dir}")
    finally:
        pipeline.accelerator.end_training()


if __name__ == "__main__":
    main()
