"""Search on a tiny archive, so no download is needed."""
import pytest

from newsroom import archive
from newsroom.data import Article


@pytest.fixture(autouse=True)
def tiny_archive(monkeypatch):
    texts = {
        "train-0": ("Der Abgasskandal bei Volkswagen weitet sich aus.", "Wirtschaft"),
        "train-1": ("Volkswagen ruft viele Autos zurück.", "Wirtschaft"),
        "test-0": ("Der Kandidat gewinnt die Wahl.", "Inland"),
        "test-1": ("Rapid gewinnt das Derby gegen Austria.", "Sport"),
    }
    articles = {key: Article(key, text, topic) for key, (text, topic) in texts.items()}
    topics = {key: {"topic": a.topic, "confidence": 0.9} for key, a in articles.items()}
    topics["train-1"]["confidence"] = 0.4  # the classifier is not sure here
    monkeypatch.setattr(archive, "load_archive", lambda: articles)
    monkeypatch.setattr(archive, "load_article_topics", lambda: topics)
    archive.load_index.cache_clear()
    yield
    archive.load_index.cache_clear()


def test_best_match_comes_first():
    assert archive.search_archive("Abgasskandal Volkswagen")["hits"][0]["id"] == "train-0"


def test_a_word_in_no_article_is_counted_as_zero():
    result = archive.search_archive("ChatGPT Volkswagen")
    assert result["articles_containing_word"] == {"chatgpt": 0, "volkswagen": 2}


def test_only_unknown_words_give_no_hits():
    assert archive.search_archive("ChatGPT")["hits"] == []


def test_word_forms_match():
    assert archive.search_archive("Kandidaten")["hits"][0]["id"] == "test-0"


def test_topic_filter_hides_only_articles_the_classifier_is_sure_about():
    ids = [hit["id"] for hit in archive.search_archive("Volkswagen", topic="Sport")["hits"]]
    assert ids == ["train-1"]


def test_unknown_article():
    assert archive.get_article("train-999999") is None
