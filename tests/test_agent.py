"""The agent's promises, tested with a fake model. No internet, no saved classifier."""
import json
from types import SimpleNamespace

import pytest

from newsroom import agent
from newsroom.checker import ClaimCheck

ARTICLES = {f"train-{i}": f"Artikel {i}. Das ist der Text." for i in range(30)}


class FakeMessage(SimpleNamespace):
    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content, "tool_calls": self.tool_calls}


def asks_for(*calls):
    """A model answer that asks for tools: asks_for(("get_article", {"article_id": "train-1"}))."""
    return FakeMessage(content="", tool_calls=[
        {"id": f"call-{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        for i, (name, arguments) in enumerate(calls)
    ])


DONE = FakeMessage(content="DONE", tool_calls=None)
SEARCH = ("search_archive", {"query": "VW Skandal"})


def open_(article_id):
    return ("get_article", {"article_id": article_id})


def make_draft(*pairs, coverage="full", missing=""):
    bullets = [agent.DraftBullet(article_id=article_id, text=text) for article_id, text in pairs]
    return agent.Draft(request_language="German", missing=missing, coverage=coverage, bullets=bullets)


THREE = [("train-1", "eins"), ("train-1", "zwei"), ("train-1", "drei")]


@pytest.fixture
def fake(monkeypatch):
    """Scripted research answers, drafts and rewrites. A text with "falsch" fails the check."""
    script = SimpleNamespace(research=[], drafts=[], rewrites=[], asked=[], checked=[], cost=0.0)

    def chat(name, model, messages, calls, **_):
        script.asked.append(name)
        calls.append(agent.llm.Call(name, model, 10, 5, script.cost, 0.1))
        return script.research.pop(0) if len(script.research) > 1 else script.research[0]

    def ask(name, model, messages, schema, calls, **_):
        script.asked.append(name)
        calls.append(agent.llm.Call(name, model, 10, 5, script.cost, 0.1))
        return script.drafts.pop(0) if schema is agent.Draft else agent.Rewrite(text=script.rewrites.pop(0))

    def check_claim(doc, claim, calls=None):
        script.checked.append(claim)
        if "falsch" in claim:
            return ClaimCheck(label="unsupported", confidence=0.9, evidence=[], problem="steht nicht da")
        return ClaimCheck(label="supported", confidence=0.9, evidence=["Das ist der Text."], problem="")

    monkeypatch.setattr(agent.llm, "chat", chat)
    monkeypatch.setattr(agent.llm, "ask", ask)
    monkeypatch.setattr(agent, "check_claim", check_claim)
    monkeypatch.setattr(agent, "get_article", ARTICLES.get)
    monkeypatch.setattr(agent, "search_archive", lambda query, topic=None: {"articles_containing_word": {}, "hits": []})
    return script


def test_normal_run_is_covered_and_every_bullet_is_checked(fake):
    fake.research = [asks_for(SEARCH), asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "covered"
    assert [b.article_ids for b in briefing.bullets] == [["train-1"]] * 3
    assert sorted(fake.checked) == ["drei", "eins", "zwei"]
    assert [use.tool for use in briefing.trace.tool_calls] == ["search_archive", "get_article"] + ["check_claim"] * 3


def test_endless_research_stops_and_the_agent_still_writes(fake):
    fake.research = [asks_for(open_("train-1")), asks_for(SEARCH)]  # the last answer repeats forever
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.trace.rounds == agent.MAX_ROUNDS
    assert briefing.trace.limit_hit == "rounds"
    assert len(briefing.bullets) == 3


def test_too_many_tool_calls_in_one_round_are_cut(fake):
    fake.research = [asks_for(open_("train-1"), *[SEARCH] * 50)]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    research = [use for use in briefing.trace.tool_calls if use.tool != "check_claim"]
    assert len(research) == agent.MAX_TOOL_CALLS
    assert briefing.trace.limit_hit == "tool calls"


def test_article_limit(fake):
    fake.research = [asks_for(*[open_(f"train-{i}") for i in range(15)])]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert sum(use.result.endswith("words") for use in briefing.trace.tool_calls) == agent.MAX_ARTICLES


def test_cost_limit_stops_research(fake):
    fake.cost = 0.03
    fake.research = [asks_for(open_("train-1")), asks_for(SEARCH)]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.trace.limit_hit == "cost"
    assert briefing.trace.rounds == 2


def test_bad_bullet_is_rewritten_once_then_dropped_and_listed(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, ("train-1", "falsch"))]
    fake.rewrites = ["immer noch falsch"]
    briefing, versions = agent.write_briefing("Frage")
    assert fake.asked.count("rewrite") == 1
    assert [d.text for d in briefing.dropped] == ["immer noch falsch"]
    assert briefing.dropped[0].reason == "steht nicht da"
    assert briefing.status == "partly_covered"
    assert len(versions) == 5  # both wordings are kept for the hand check


def test_good_rewrite_is_checked_again_and_released(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, ("train-1", "falsch"))]
    fake.rewrites = ["jetzt richtig"]
    briefing, _ = agent.write_briefing("Frage")
    assert "jetzt richtig" in fake.checked
    assert len(briefing.bullets) == 4 and not briefing.dropped


def test_bullet_about_an_unopened_article_is_not_accepted(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, ("train-2", "nie geöffnet"))]
    briefing, _ = agent.write_briefing("Frage")
    assert "nie geöffnet" not in [b.text for b in briefing.bullets]
    assert "nie geöffnet" not in fake.checked


def test_nothing_opened_means_not_covered_without_a_draft_call(fake):
    fake.research = [asks_for(SEARCH), DONE]
    briefing, _ = agent.write_briefing("Wie hat ChatGPT die Arbeit verändert?")
    assert briefing.status == "not_covered"
    assert briefing.bullets == [] and briefing.missing
    assert "draft" not in fake.asked


def test_coverage_none_removes_bullets_the_model_wrote_anyway(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, coverage="none", missing="alles")]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "not_covered" and briefing.bullets == []


def test_second_look_happens_once(fake):
    fake.research = [asks_for(open_("train-1")), DONE, asks_for(open_("train-2")), DONE]
    fake.drafts = [make_draft(*THREE, coverage="partial", missing="x") for _ in range(2)]
    briefing, _ = agent.write_briefing("Frage")
    assert fake.asked.count("draft") == 2
    assert briefing.status == "partly_covered"


def test_second_look_without_a_new_article_keeps_the_draft(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, coverage="partial", missing="x")]
    briefing, _ = agent.write_briefing("Frage")
    assert fake.asked.count("draft") == 1
    assert len(briefing.bullets) == 3


def test_crash_during_the_check_releases_nothing(fake, monkeypatch):
    def crash(*_):
        raise RuntimeError("kaputt")
    monkeypatch.setattr(agent, "check_claim", crash)
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "failed" and briefing.bullets == []
    assert (briefing.trace.model_calls, briefing.trace.rounds) == (3, 2)  # the cost of a failed run is still reported


def test_broken_tool_arguments_do_not_crash_the_run(fake):
    broken = asks_for(SEARCH)
    broken.tool_calls[0]["function"]["arguments"] = "{not json"
    fake.research = [broken, asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "covered"


def test_no_second_look_after_the_last_round(fake):
    searches = [asks_for(SEARCH)] * (agent.MAX_ROUNDS - 2)
    fake.research = [asks_for(open_("train-1")), *searches, DONE]  # DONE comes in the very last round
    fake.drafts = [make_draft(*THREE, coverage="partial", missing="x")]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.trace.rounds == agent.MAX_ROUNDS
    assert briefing.trace.limit_hit == "rounds"


@pytest.mark.parametrize("rewrite", ["", "falsch"])
def test_a_rejected_wording_gets_no_second_chance(fake, rewrite):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, ("train-1", "falsch"))]
    fake.rewrites = [rewrite]  # empty or unchanged
    briefing, _ = agent.write_briefing("Frage")
    assert fake.checked.count("falsch") == 1
    assert [d.text for d in briefing.dropped] == ["falsch"]


@pytest.mark.parametrize("arguments", ['"VW"', "[]", "null"])
def test_tool_arguments_that_are_not_an_object_do_not_crash_the_run(fake, arguments):
    odd = asks_for(("no_such_tool", {}))
    odd.tool_calls[0]["function"]["arguments"] = arguments
    fake.research = [odd, asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "covered"


def test_a_failed_run_still_reports_the_limit_it_hit(fake, monkeypatch):
    def crash(*_):
        raise RuntimeError("kaputt")
    monkeypatch.setattr(agent, "check_claim", crash)
    fake.research = [asks_for(open_("train-1")), asks_for(SEARCH)]
    fake.drafts = [make_draft(*THREE)]
    briefing, _ = agent.write_briefing("Frage")
    assert (briefing.status, briefing.trace.limit_hit) == ("failed", "rounds")


def test_full_coverage_with_something_missing_is_only_partly_covered(fake):
    fake.research = [asks_for(open_("train-1")), DONE]
    fake.drafts = [make_draft(*THREE, coverage="full", missing="der zweite Teil")]
    briefing, _ = agent.write_briefing("Frage")
    assert briefing.status == "partly_covered"
