"""Load 10kGNAD and give every article a stable id.

The dataset has no ids, so an id is the split plus the row number: train-0, test-0.
"""
from dataclasses import dataclass
from functools import lru_cache

from datasets import load_dataset


@dataclass(frozen=True)
class Article:
    id: str
    text: str
    topic: str


@lru_cache(maxsize=1)
def load_splits() -> dict[str, list[Article]]:
    """Return {"train": [...], "test": [...]}."""
    dataset = load_dataset("community-datasets/gnad10")
    names = dataset["train"].features["label"].names
    return {
        split: [
            Article(id=f"{split}-{row}", text=item["text"], topic=names[item["label"]])
            for row, item in enumerate(dataset[split])
        ]
        for split in ("train", "test")
    }


@lru_cache(maxsize=1)
def load_archive() -> dict[str, Article]:
    """All articles from both splits, by id. This is the agent's archive."""
    splits = load_splits()
    return {article.id: article for article in splits["train"] + splits["test"]}
