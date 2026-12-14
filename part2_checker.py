"""Test check_claim.

uv run part2_checker.py practice   own claims about 10kGNAD articles. The prompt is tuned only on these.
uv run part2_checker.py            the exam on LLM-AggreFact. Its texts are never saved or printed.
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from datasets import load_dataset

from newsroom import ROOT, llm
from newsroom.checker import SYSTEM_PROMPT, ClaimCheck, check_claim
from newsroom.data import load_archive
from newsroom.llm import BudgetExceeded, Call, LLMError
from newsroom.metrics import wilson_interval

SEED = 42
PARALLEL_CLAIMS = 8
WORD_OVERLAP = 0.8
HIGH_CONFIDENCE = 0.98  # chosen on the practice claims: most mistakes were below it

TRUE, FALSE = "supported", "unsupported"

# Article id, claim, correct label, and why the claim is here. Every label was checked by reading the article.
PRACTICE = [
    ("train-4436", "Laut EU-Kommission umfasst das Griechenland-Paket höchstens 86 Milliarden Euro, verteilt über drei "
                   "Jahre.", TRUE, "two sentences combined"),
    ("train-7094", "Schmider wurde 2003 zu elfeinhalb Jahren Haft verurteilt, saß davon aber nur rund zwei Drittel ab.",
     TRUE, "two sentences combined"),
    ("train-7094", "Ab 5. Oktober müssen sich in Frauenfeld neben Manfred Schmider auch seine Ex-Frau und ein Anwalt "
                   "vor Gericht verantworten.", TRUE, "two sentences combined"),
    ("train-1839", "Nach eigenen Angaben hat die FPÖ im Wiener Wahlkampf keine teure Wahlzentrale.", TRUE, "paraphrase"),
    ("train-851", "Bisher fällt pro Schuljahr nur etwa einer von 200 Volksschülern durch.", TRUE, "simple sum"),
    ("train-665", "Anders als die Türkei stufen die USA die syrische Kurdenpartei PYD nicht als Terrororganisation ein.",
     TRUE, "paraphrase"),
    ("train-1115", "Auch gemeinsam kommen PSOE und Podemos nicht auf eine absolute Mehrheit im Parlament.", TRUE,
     "simple sum"),
    ("train-7910", "Der Genfer Totenschein der Kaiserin nennt einen falschen Geburtsort: Possenhofen statt München.",
     TRUE, "paraphrase"),
    ("train-1150", "Rund ein Zehntel der menschlichen Gene ist laut einer Studie für das Überleben der Zelle "
                   "unverzichtbar.", TRUE, "paraphrase"),
    ("train-3933", "Die mechanische Swiss Alp Watch kostet mehr als die vergoldete Apple Watch, und es gibt nur 50 "
                   "Stück davon.", TRUE, "two sentences combined"),
    ("train-1035", "Kim Davis kommt erst frei, wenn sie zusagt, sich bei der Trauung homosexueller Paare an das Gesetz "
                   "zu halten.", TRUE, "paraphrase"),
    ("train-6489", "San Antonio und Cleveland überstanden die erste Playoff-Runde ohne eine einzige Niederlage.", TRUE,
     "paraphrase"),
    ("train-422", "In Cologne, a proposal for same-sex traffic light couples failed although the CDU voted for it.",
     TRUE, "translation"),

    ("train-1115", "Die PSOE verlor bei der Parlamentswahl 63 Mandate und kam nur noch auf 90 Sitze.", FALSE,
     "wrong number"),
    ("train-1456", "Laut Pew beziehen 66 Prozent der erwachsenen US-Bürger Nachrichten über Facebook.", FALSE,
     "wrong number"),
    ("train-422", "In der Kölner Bezirksvertretung stimmten die Grünen für die Ampelpärchen, die CDU war dagegen.",
     FALSE, "swapped names"),
    ("train-6555", "PKF-Geschäftsführer Andreas Staribacher war ein Jahr lang Mitglied des ORF-Stiftungsrates.", FALSE,
     "swapped names"),
    ("train-665", "Die YPG meldete türkische Angriffe westlich des Euphrat am 24. und 25. Oktober.", FALSE,
     "wrong place"),
    ("train-7094", "Manfred Schmider hat mit Hilfe Schweizer Finanzinstitute Vermögenswerte veruntreut.", FALSE,
     "stronger than the source"),
    ("train-851", "Das Sitzenbleiben in der Volksschule wird abgeschafft, und bis zur dritten Klasse gibt es keine "
                  "Ziffernnoten mehr.", FALSE, "stronger than the source"),
    ("train-4436", "Das Griechenland-Paket wird kleiner als 86 Milliarden Euro, weil sich der IWF beteiligt.", FALSE,
     "stronger than the source"),
    ("train-6134", "The Austrian and Swiss football leagues have permanently ruled out a joint league.", FALSE,
     "stronger than the source"),
    ("train-851", "Volksanwalt Peter Fichtenbauer sagt, positive Effekte beim Wiederholen einer Klasse seien sehr "
                  "selten.", FALSE, "wrong speaker"),
    ("train-4436", "Das deutsche Finanzministerium hält es für möglich, dass Griechenland am Ende viel weniger Geld "
                   "braucht.", FALSE, "wrong speaker"),
    ("train-7910", "Luigi Lucheni, der die Kaiserin in Genf tötete, war ein italienischer Anarchist.", FALSE,
     "true but not in the article"),
    ("train-1035", "Das Urteil zur landesweiten Homo-Ehe fiel im Fall Obergefell gegen Hodges.", FALSE,
     "true but not in the article"),

    # The first prompt got everything above right at once, so these are harder: longer, with one small thing off.
    ("train-7094", "Flowtex verkaufte Bohrgeräte, die es großteils gar nicht gab. Der Schaden lag bei 2,6 Milliarden "
                   "Euro, Schweizer Ermittler beschlagnahmten Werte in zweistelliger Millionenhöhe.", TRUE, "long"),
    ("train-665", "Davutoglu verlegte den Abschuss eines syrischen Hubschraubers ins vergangene Jahr, tatsächlich "
                  "geschah er erst im Mai dieses Jahres.", TRUE, "long"),
    ("train-6134", "Beide Ligen lehnen die gemeinsame Liga ab. Probleme sehen sie unter anderem bei den "
                   "Europacup-Plätzen, beim Abstieg und bei der Vermarktung.", TRUE, "long"),
    ("train-1456", "44 Prozent der erwachsenen US-Bürger bekommen laut Pew Nachrichten über Facebook, 62 Prozent über "
                   "soziale Netzwerke insgesamt.", TRUE, "long"),
    ("train-6555", "KPMG Austria und PKF Wien lösen im Oktober 2015 BDO Austria und Grant Thornton Unitreu als "
                   "ORF-Prüfer ab.", TRUE, "two sentences combined"),
    ("train-1839", "Die FPÖ plant drei Plakatwellen. In den beiden späteren soll es auch um Asyl und Arbeitslosigkeit "
                   "gehen.", TRUE, "two sentences combined"),
    ("train-7910", "Der Totenschein der Kaiserin wird dauerhaft gezeigt, ihre Seidenstiefletten dagegen nicht.", TRUE,
     "two sentences combined"),
    ("train-7094", "Flowtex verkaufte Bohrgeräte, die es großteils gar nicht gab. Der Schaden lag bei 2,6 Milliarden "
                   "Euro, Schweizer Ermittler beschlagnahmten Werte in dreistelliger Millionenhöhe.", FALSE,
     "wrong number"),
    ("train-3933", "Laut The Verge hat die Swiss Alp Watch die gleichen Maße wie die kleinere Apple Watch mit 38 "
                   "Millimetern.", FALSE, "wrong speaker"),
    ("train-422", "Die Kölner Grünen begründeten ihr Nein zu den Ampelpärchen damit, dass sie im Wahlkampf nicht auf "
                  "der Seite der SPD stehen wollen.", FALSE, "wrong speaker"),
    ("train-665", "Nach dem syrischen Hubschrauber im Mai schoss die Türkei diesen Monat auch eine russische Drohne "
                  "ab.", FALSE, "stronger than the source"),
    ("train-6134", "Die gemeinsame Liga scheitert vor allem daran, dass die Statuten der Fußballverbände sie nicht "
                   "zulassen.", FALSE, "stronger than the source"),
    ("train-6489", "Golden State fehlt nur noch ein Sieg, muss nun aber wegen einer Knieverletzung auf Stephen Curry "
                   "verzichten.", FALSE, "stronger than the source"),
    ("train-1456", "Laut Facebook ergab eine interne Untersuchung, dass niemand gegen die eigenen Richtlinien "
                   "verstoßen hat.", FALSE, "stronger than the source"),
]


def check_all(pairs: list[tuple[str, str]], calls: list[Call]) -> list[ClaimCheck | None]:
    """Check (doc, claim) pairs at the same time. None means the call failed after all retries."""
    def check(pair: tuple[str, str]) -> ClaimCheck | None:
        try:
            return check_claim(*pair, calls=calls)
        except BudgetExceeded:
            raise  # every later claim would fail too, and the result would be worthless
        except LLMError:
            return None

    with ThreadPoolExecutor(PARALLEL_CLAIMS) as pool:
        return list(pool.map(check, pairs))


def label_of(check: ClaimCheck | None) -> str:
    """No answer must never let a claim through."""
    return check.label if check else FALSE


def share(hits: int, total: int) -> dict[str, Any]:
    """A share with its 95% Wilson interval. With nothing to count there is no share."""
    return {
        "hits": hits,
        "total": total,
        "share": hits / total if total else None,
        "interval_95": wilson_interval(hits, total) if total else None,
    }


def scores(human: list[str], predicted: list[str]) -> dict[str, Any]:
    """What matters to an editor, the most important first."""
    pairs = list(zip(human, predicted, strict=True))
    caught = share(pairs.count((FALSE, FALSE)), human.count(FALSE))
    blocked = share(pairs.count((TRUE, FALSE)), human.count(TRUE))
    return {
        "false_claims_caught": caught,
        "true_claims_blocked": blocked,
        "supported_is_right": share(pairs.count((TRUE, TRUE)), predicted.count(TRUE)),
        "balanced_accuracy": (caught["share"] + 1 - blocked["share"]) / 2,
        "accuracy": share(sum(h == p for h, p in pairs), len(pairs)),
    }


def confidence_report(human: list[str], checks: list[ClaimCheck | None]) -> dict[str, Any]:
    """Confidence is useful if the checker is wrong more often when it says it is less sure."""
    answered = [(check.confidence, check.label != h) for h, check in zip(human, checks, strict=True) if check]
    high = [wrong for confidence, wrong in answered if confidence >= HIGH_CONFIDENCE]
    low = [wrong for confidence, wrong in answered if confidence < HIGH_CONFIDENCE]
    return {
        "threshold": HIGH_CONFIDENCE,
        "wrong_when_high": share(sum(high), len(high)),
        "wrong_when_low": share(sum(low), len(low)),
    }


def overlap_label(doc: str, claim: str) -> str:
    """A baseline without a model: are most words of the claim somewhere in the source?"""
    source = set(re.findall(r"\w+", doc.lower()))
    words = re.findall(r"\w+", claim.lower())
    return TRUE if sum(word in source for word in words) >= WORD_OVERLAP * len(words) else FALSE


def run_facts(calls: list[Call]) -> dict[str, Any]:
    """The prompt's hash shows that practice and exam used the same prompt."""
    return {
        "model": llm.CHECKER_MODEL,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "model_calls": len(calls),
        "cost_usd": sum(call.cost_usd for call in calls),
    }


def save(name: str, result: dict[str, Any]) -> None:
    path = ROOT / "results" / name
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def show(title: str, result: dict[str, Any]) -> None:
    print(f"\n{title}")
    for name, value in result.items():
        if isinstance(value, dict) and value["total"]:
            low, high = value["interval_95"]
            print(f"  {name:22} {value['hits']:>3} of {value['total']:<3} = {value['share']:.3f} [{low:.3f}, {high:.3f}]")
        elif isinstance(value, float):
            print(f"  {name:22} {value:.3f}")


def practice() -> None:
    archive = load_archive()
    calls: list[Call] = []
    human = [label for _, _, label, _ in PRACTICE]
    checks = check_all([(archive[article_id].text, claim) for article_id, claim, _, _ in PRACTICE], calls)
    result = scores(human, [label_of(check) for check in checks])
    rows = [
        {"article": article_id, "claim": claim, "human": label, "kind": kind,
         "predicted": label_of(check), "check": check.model_dump() if check else None}
        for (article_id, claim, label, kind), check in zip(PRACTICE, checks, strict=True)
    ]
    save("checker_practice.json", {
        **run_facts(calls), "failed_calls": checks.count(None), "checker": result,
        "confidence": confidence_report(human, checks), "rows": rows,
    })
    show("Practice claims", result)
    for row in rows:
        if row["predicted"] != row["human"]:
            print(f"  WRONG ({row['kind']}, {row['article']}): {row['claim']}\n    {row['check']}")


def exam() -> None:
    dataset = load_dataset("lytang/LLM-AggreFact", split="test")
    cnn = dataset.filter(lambda r: r["dataset"] == "AggreFact-CNN")
    cnn = cnn.add_column("row", list(range(len(cnn))))  # lets us name a claim without saving its text

    # Sample A is the one from the task. It has very few false claims, and those matter most to an editor.
    # So sample B takes all false claims and the same number of true ones.
    false_claims = cnn.filter(lambda r: r["label"] == 0)
    true_claims = cnn.filter(lambda r: r["label"] == 1).shuffle(seed=SEED).select(range(len(false_claims)))
    samples = {
        "A": list(cnn.shuffle(seed=SEED).select(range(100))),
        "B": list(false_claims) + list(true_claims),
    }

    unique = {item["row"]: item for items in samples.values() for item in items}
    calls: list[Call] = []
    verdicts = check_all([(item["doc"], item["claim"]) for item in unique.values()], calls)
    checks = dict(zip(unique, verdicts, strict=True))

    result: dict[str, Any] = {
        **run_facts(calls), "claims_checked": len(unique), "failed_calls": verdicts.count(None), "samples": {},
    }
    rows = []
    for name, items in samples.items():
        human = [TRUE if item["label"] == 1 else FALSE for item in items]
        sample_checks = [checks[item["row"]] for item in items]
        predicted = [label_of(check) for check in sample_checks]
        result["samples"][name] = {
            "claims": len(items),
            "failed_calls": sample_checks.count(None),
            "checker": scores(human, predicted),
            "always_supported": scores(human, [TRUE] * len(items)),
            "word_overlap": scores(human, [overlap_label(item["doc"], item["claim"]) for item in items]),
            "confidence": confidence_report(human, sample_checks),
        }
        for system in ("checker", "always_supported", "word_overlap", "confidence"):
            show(f"Sample {name}, {system}", result["samples"][name][system])
        rows += [
            {"row": item["row"], "sample": name, "human": h, "predicted": p,
             "confidence": check.confidence if check else None, "failed_call": check is None}
            for item, h, p, check in zip(items, human, predicted, sample_checks, strict=True)
        ]
    save("checker_eval.json", {**result, "rows": rows})
    print(f"\n{len(unique)} claims, {result['failed_calls']} failed calls, {result['cost_usd']:.4f} USD")


if __name__ == "__main__":
    practice() if sys.argv[1:] == ["practice"] else exam()
