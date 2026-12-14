"""The archive: BM25 search over all articles (train and test), and get_article()."""
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import bm25s
import numpy as np
import Stemmer

from newsroom import ROOT
from newsroom.data import load_archive
from newsroom.topic_model import MODEL_PATH, classify_many

HITS = 6
PREVIEW_CHARACTERS = 300
SURE = 0.70  # the topic filter hides an article only if the classifier is this sure of another topic
TOPICS_PATH = ROOT / "models" / "article_topics.json"

_stemmer = Stemmer.Stemmer("german")


def tokenize(text: str) -> list[str]:
    """Lower case, then German word stems: "Kandidaten" and "Kandidat" become the same token."""
    return _stemmer.stemWords(re.findall(r"\w+", text.lower()))


@dataclass
class Index:
    ids: list[str]
    bm25: bm25s.BM25
    articles_with: Counter  # in how many articles each word stem occurs


@lru_cache(maxsize=1)
def load_index() -> Index:
    articles = load_archive()
    tokens = [tokenize(article.text) for article in articles.values()]
    bm25 = bm25s.BM25()
    bm25.index(tokens, show_progress=False)
    articles_with = Counter(word for words in tokens for word in set(words))
    return Index(ids=list(articles), bm25=bm25, articles_with=articles_with)


@lru_cache(maxsize=1)
def load_article_topics() -> dict[str, dict]:
    """The classifier's topic for every article. Made once, then read from disk."""
    if TOPICS_PATH.exists() and TOPICS_PATH.stat().st_mtime >= MODEL_PATH.stat().st_mtime:
        return json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    articles = load_archive()
    answers = classify_many([article.text for article in articles.values()])
    topics = dict(zip(articles, answers))
    TOPICS_PATH.write_text(json.dumps(topics), encoding="utf-8")
    return topics


def search_archive(query: str, topic: str | None = None) -> dict:
    """Best matches for the query, and how many articles contain each query word.

    BM25 always finds something. The counts show when the important word is simply not there.
    """
    index = load_index()
    words = re.findall(r"\w+", query.lower())
    counts = {word: index.articles_with[tokenize(word)[0]] for word in words}
    known = [token for token in tokenize(query) if index.articles_with[token]]
    if not known:
        return {"articles_containing_word": counts, "hits": []}

    scores = index.bm25.get_scores(known)
    if topic:
        for row, article_id in enumerate(index.ids):
            guess = load_article_topics()[article_id]
            if guess["topic"] != topic and guess["confidence"] >= SURE:
                scores[row] = 0.0

    articles = load_archive()
    hits = []
    for row in np.argsort(-scores)[:HITS]:
        if scores[row] > 0:
            article = articles[index.ids[row]]
            preview = article.text[:PREVIEW_CHARACTERS]
            hits.append({"id": article.id, "score": round(float(scores[row]), 2), "preview": preview})
    return {"articles_containing_word": counts, "hits": hits}


def get_article(article_id: str) -> str | None:
    """The full text, or None if there is no such article."""
    article = load_archive().get(article_id)
    return article.text if article else None
