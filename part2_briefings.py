"""Part 2: run the six requests, or one of your own: uv run part2_briefings.py "Your question" """
import json
import sys
from dataclasses import asdict

from newsroom import ROOT
from newsroom.agent import Briefing, write_briefing
from newsroom.archive import load_article_topics, load_index

REQUESTS = {
    "1-vw": "VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?",
    "2-heta": "Hypo Alpe Adria und Heta: Wie ist der Stand der Abwicklung?",
    "3-wahl": "Bundespräsidentenwahl: Wer sind die Kandidaten und wie verlief die Wahl?",
    "4-chatgpt": "Wie hat ChatGPT die Arbeit in Redaktionen verändert?",
    # Own choice 1: an English question to a German archive.
    "5-panama": "What did the Panama Papers reveal, and what did they mean for Austria?",
    # Own choice 2, a trap: every model knows the answer, but the archive ends before the vote.
    "6-brexit": "Wie ging das Brexit-Referendum im Juni 2016 aus?",
}
FOLDER = ROOT / "results" / "briefings"


def show(briefing: Briefing) -> None:
    trace = briefing.trace
    print(f"\n{briefing.request}\n  {briefing.status}, {trace.cost_usd * 100:.2f} cents, {trace.seconds} s")
    for bullet in briefing.bullets:
        print(f"  + {bullet.text} {bullet.article_ids}")
    for bullet in briefing.dropped:
        print(f"  - dropped: {bullet.text} {bullet.article_ids}\n    reason: {bullet.reason}")
    if briefing.missing:
        print(f"  missing: {briefing.missing}")


def main() -> None:
    # Load everything slow first, so the measured time is the agent's and not the disk's.
    load_index()
    load_article_topics()

    if len(sys.argv) > 1:
        briefing, _ = write_briefing(sys.argv[1])
        print(briefing.model_dump_json(indent=2))
        return

    FOLDER.mkdir(parents=True, exist_ok=True)
    wordings = []  # every wording the agent tried, also the rejected ones: the hand check needs both
    for name, request in REQUESTS.items():
        briefing, versions = write_briefing(request)
        (FOLDER / f"{name}.json").write_text(briefing.model_dump_json(indent=2), encoding="utf-8")
        for version in versions:
            check = version.check.model_dump() if version.check else None
            wordings.append({"request": name, **asdict(version), "check": check})
        show(briefing)
    text = json.dumps(wordings, indent=2, ensure_ascii=False)
    (ROOT / "results" / "wordings.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
