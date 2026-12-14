"""Offline tests for the checker. The model is replaced by a fixed answer."""
import pytest

import part2_checker
from newsroom import checker
from newsroom.checker import CheckerAnswer, ClaimCheck, check_claim, split_sentences
from newsroom.llm import BudgetExceeded, LLMError

DOC = "Die Firma zahlte am 24. April 3,5 Mio. Euro. Huber bestreitet das. Das Verfahren läuft."


@pytest.fixture
def model_says(monkeypatch):
    """Let the fake model give this answer to the next check."""
    def set_answer(label="supported", confidence=0.9, sentences=(1,), problem=""):
        answer = CheckerAnswer(problem=problem, label=label, confidence=confidence, sentences=list(sentences))
        monkeypatch.setattr(checker, "ask", lambda **_: answer)
    return set_answer


def test_dates_amounts_and_abbreviations_do_not_end_a_sentence():
    assert split_sentences(DOC) == [
        "Die Firma zahlte am 24. April 3,5 Mio. Euro.", "Huber bestreitet das.", "Das Verfahren läuft.",
    ]
    assert len(split_sentences("Das gilt z. B. für Dr. Huber und 2 Mrd. Euro.")) == 1


def test_other_sentence_ends_do_split():
    assert split_sentences("Wirklich? Ja! (Das sagte er.) Dann ging er.") == [
        "Wirklich?", "Ja!", "(Das sagte er.)", "Dann ging er.",
    ]


@pytest.mark.parametrize("text", [DOC, "", "Ohne Punkt am Ende", "Eins.  Zwei ...\nDrei?! Vier (u. a. fünf). \"Sechs.\" "])
def test_no_text_is_lost(text):
    assert " ".join(split_sentences(text)).split() == text.split()


def test_evidence_is_copied_from_the_source(model_says):
    model_says(sentences=[2, 1])
    result = check_claim(DOC, "Huber bestreitet die Zahlung.")
    assert result.label == "supported"
    assert result.evidence == ["Huber bestreitet das.", "Die Firma zahlte am 24. April 3,5 Mio. Euro."]


def test_invented_and_repeated_sentence_numbers_are_ignored(model_says):
    model_says(sentences=[99, 0, -1, 3, 3])
    assert check_claim(DOC, "Das Verfahren läuft.").evidence == ["Das Verfahren läuft."]


@pytest.mark.parametrize("sentences", [[], [99]])
def test_supported_without_a_real_sentence_is_unsupported(model_says, sentences):
    model_says(label="supported", sentences=sentences)
    result = check_claim(DOC, "Huber zahlte.")
    assert result.label == "unsupported"
    assert result.evidence == []
    assert result.problem


def test_at_most_four_evidence_sentences(model_says):
    model_says(sentences=[1, 2, 3, 4, 5, 6])
    assert check_claim("Eins. Zwei. Drei. Vier. Fünf. Sechs.", "Zahlen.").evidence == ["Eins.", "Zwei.", "Drei.", "Vier."]


@pytest.mark.parametrize(("given", "expected"), [(1.7, 1.0), (-0.2, 0.0), (0.4, 0.4)])
def test_confidence_stays_between_0_and_1(model_says, given, expected):
    model_says(confidence=given)
    assert check_claim(DOC, "Das Verfahren läuft.").confidence == expected


def test_failed_call_counts_as_unsupported_but_the_spend_cap_stops_the_run(monkeypatch):
    def fail(error):
        def check(*_, **__):
            raise error
        return check

    monkeypatch.setattr(part2_checker, "check_claim", fail(LLMError("down")))
    assert part2_checker.check_all([(DOC, "Huber zahlte.")], []) == [None]
    assert part2_checker.label_of(None) == "unsupported"

    monkeypatch.setattr(part2_checker, "check_claim", fail(BudgetExceeded("cap")))
    with pytest.raises(BudgetExceeded):
        part2_checker.check_all([(DOC, "Huber zahlte.")], [])


def test_scores_on_a_tiny_example():
    human = ["unsupported", "unsupported", "supported", "supported", "supported"]
    predicted = ["unsupported", "supported", "supported", "supported", "unsupported"]
    result = part2_checker.scores(human, predicted)
    assert (result["false_claims_caught"]["hits"], result["false_claims_caught"]["total"]) == (1, 2)
    assert (result["true_claims_blocked"]["hits"], result["true_claims_blocked"]["total"]) == (1, 3)
    assert (result["supported_is_right"]["hits"], result["supported_is_right"]["total"]) == (2, 3)
    assert result["balanced_accuracy"] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_confidence_report_splits_right_and_wrong_answers():
    def check(confidence):
        return ClaimCheck(label="supported", confidence=confidence, evidence=[], problem="")
    result = part2_checker.confidence_report(["supported", "unsupported", "supported"], [check(1.0), check(0.5), None])
    assert (result["wrong_when_high"]["hits"], result["wrong_when_high"]["total"]) == (0, 1)
    assert (result["wrong_when_low"]["hits"], result["wrong_when_low"]["total"]) == (1, 1)
