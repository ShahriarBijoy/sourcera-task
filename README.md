# Route the wire, then write a checked briefing

A topic classifier for 10kGNAD, and an agent that writes 3 to 5 bullets from the archive and checks each one against its source before it is released.

## Run it locally

You need Python 3.12 or 3.13 and an [OpenRouter](https://openrouter.ai/keys) key for Part 2. Part 1 and the tests need no key.

**1. Get the code**

```bash
git clone https://github.com/ShahriarBijoy/sourcera-task.git
cd sourcera-task
```

**2. Install**, with [uv](https://docs.astral.sh/uv/) or with pip:

```bash
uv sync
```

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The commands below are written for uv. With pip, write `python` instead of `uv run`, and `python -m pytest` for the tests.

**3. Add your keys.** Copy `.env.example` to `.env` and fill it in:

- `OPENROUTER_API_KEY` is needed for Part 2.
- `HF_TOKEN` is only needed for the checker evaluation. Use a read token from Hugging Face, and first accept the terms of [LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact).

**4. Run the tests.** They use a fake model, so they need no key and no internet. Expected: `53 passed`.

```bash
uv run pytest
```

**5. Run it.** Start with Part 1, because the agent's search uses the model it saves. The first run downloads the articles.

| Command | What it does | Takes | Costs |
|---|---|---|---|
| `uv run part1_topics.py` | trains and tests the classifier, saves it to `models/` | 10 to 15 minutes | nothing |
| `uv run part2_briefings.py "Your question"` | one briefing, printed as JSON | half a minute, the first time a little over one | about 1 cent |
| `uv run part2_briefings.py` | the six requests below, saved to `results/briefings/` | 2 to 3 minutes | about 5 cents |
| `uv run part2_checker.py` | the checker on LLM-AggreFact | 1 to 2 minutes | about 4 cents |
| `uv run part2_handcheck.py score` | counts the answers of the hand check | a second | nothing |

Good questions to try: `"VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?"` and, to see it say that it does not know, `"Wie hat ChatGPT die Arbeit in Redaktionen verändert?"`

The full runs overwrite the saved files in `results/`. `git checkout results` brings ours back. All model calls together stop at 1 USD; set `PROJECT_CAP_USD` in `.env` to change that.

## The graph

```
START -> research <-> tools        the model picks search words and articles
            |  ^
            v  |                   something is missing: one more look, once
          draft                    3 to 5 bullets, one sentence each, one opened article each
            v
          check <-> rewrite        code checks every bullet; one rewrite, then drop
            v
           END                     JSON: status, bullets, dropped, missing, trace
```

- **State:** request, messages, opened articles, language, coverage, what is missing, number of drafts, and every wording of every bullet with its check. Cost, rounds and tool calls are counted outside the state, so a crashed run still reports them.
- **Why this shape:** the model is free where it has to explore (search words, which articles). It has no say over the check: code starts it, and code copies the evidence sentences, so a quote cannot be invented. If anything breaks, the status is `failed` and no bullet is released.
- **Why LangGraph:** state, branches and loops are written down as a graph, so "no bullet leaves without a check" is an edge you can point at and not a line in a prompt.
- **Limits:** 8 research rounds, 20 research tool calls, 9 articles, 0.05 USD for research. After that the agent writes from what it has opened. The rest has a fixed size: at most 2 drafts, 5 checks, 5 rewrites, 5 second checks. All model calls share 8 parallel slots, retry with backoff on rate limits, and stop at a project cap of 1 USD.
- **Search:** BM25 with German word stems. It also returns how many articles contain each query word. BM25 always finds something, so `chatgpt: 0` is how the agent learns that the archive has nothing.
- **Classifier as a tool:** `search_archive` takes an optional topic and hides articles that the Part 1 model puts in another topic with at least 70% confidence. The agent used it in 1 of 28 searches, so it hardly matters for these six requests.
- **Models:** Claude Haiku 5.5 writes, GPT-6 Luna checks, both through OpenRouter. Two vendors, so no model marks its own work. Both follow a strict JSON schema and are the small, cheap models of their families, which fits an agent that makes 4 to 17 calls per briefing. I did not compare many models before choosing. A later test with a bigger checker is under Results. Part 1 uses no language model.

## Results

### Part 1: classifier (test split, 1,028 articles, 95% bootstrap intervals)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Always the biggest topic | .031 | .163 |
| Baseline: TF-IDF on words, logistic regression | .882 [.861, .901] | .875 [.855, .895] |
| **Improved: words and character pieces** | **.897 [.876, .915]** | **.893 [.874, .911]** |
| Difference, same resamples | +.015 [.002, .027] | +.018 [.006, .029] |

| Per topic | Sport | Web | Kultur | Wissensch. | Inland | Etat | Wirtschaft | Internat. | Panorama |
|---|---|---|---|---|---|---|---|---|---|
| Precision | .99 | .93 | .88 | .89 | .87 | .93 | .84 | .90 | .84 |
| Recall | .98 | .92 | .96 | .95 | .88 | .82 | .90 | .83 | .84 |
| F1 | .99 | .93 | .92 | .92 | .87 | .87 | .87 | .87 | .84 |
| Articles | 120 | 168 | 54 | 57 | 102 | 67 | 141 | 151 | 168 |

C = 10 and the choice between the models come from 5-fold cross-validation on the training split. The most common mistake is International read as Panorama (14 of 151). One test article, `test-728`, is also in the training split.

### Checker: 100 human-labelled claims, and a second sample

The 100 claims from the task contain only 8 false ones, too few to say how many false claims get through. So sample B takes all 57 false claims of AggreFact-CNN and 57 true ones (seed 42). The samples overlap. The prompt was tuned only on 40 separate practice claims and frozen before this run.

| | Checker, sample A (100) | Checker, sample B (114) | Always "supported", A / B |
|---|---|---|---|
| **False claims caught** | 5 of 8 [.31, .86] | 37 of 57 = .65 [.52, .76] | 0 / 0 |
| True claims blocked | 16 of 92 = .17 [.11, .26] | 7 of 57 = .12 [.06, .23] | 0 / 0 |
| "Supported" is right | 76 of 79 = .96 | 50 of 70 = .71 | .92 / .50 |
| Balanced accuracy | .73 | .76 | .50 / .50 |
| Accuracy | .81 | .76 | .92 / .50 |

The order is the order that matters to an editor. A false claim that gets through ends up in print, a blocked true one costs a minute. Accuracy comes last because it misleads: on sample A, approving everything scores .92 and beats the checker. A second baseline, "80% of the claim's words are in the source", catches 1 of 57.

**The checker is a filter and not a guarantee.** About one false claim in three gets through, and confidence does not warn: all 20 that got through had a confidence of .98 or more. The test claims are English, while most of the agent's bullets are German.

**One run is not exact.** Afterwards I ran sample A three more times with nothing changed. The checker blocked 17, 14 and 12 of the 92 true claims and caught 5, 5 and 6 of the 8 false ones, so the 16 in the table is at the high end. With the model's default thinking instead of `low` it blocked 10, 12 and 11. That looks better, but I did not switch: choosing a setting on these claims would be tuning on the test. The runs are in `results/checker_repeats.json`.

**Would a bigger model check better?** I ran sample B again with GPT-6.2 Sol as the checker and changed nothing else. One check costs 17 times as much.

| Sample B | GPT-6 Luna (ours) | GPT-6.2 Sol |
|---|---|---|
| False claims caught | 37 of 57 | 40 of 57 |
| True claims blocked | 7 of 57 | 8 of 57 |
| Accuracy | .76 | .78 |
| Cost per 1,000 checks | 0.20 USD | 3.39 USD |

The difference in accuracy is +.018 [-.035, .070], so it is not a clear gain, and 17 false claims got past both. I stayed with the small one. I did not test the largest models or a bigger writer. The run is in `results/checker_bigger_model.json`.

### Hand check of 10 bullets

| | First pass, blind | After a second look |
|---|---|---|
| Released bullets that are right | 7 of 7 | 7 of 7 |
| Rejected bullets that are really wrong | 0 of 3 | 2 of 3 |
| Wrong bullets caught by the checker | none found | 2 of 2 |

The sample has 7 of the 14 released and 3 of the 4 rejected wordings from the four requests of the task. With released ones only, "caught" would always be zero, so this is a count and not a catch rate. I read English translations and did not see the checker's decision. On the first pass I marked all 10 as supported. Then I compared the three disagreements with the articles, with the checker's reasons and an AI's reading in view, and changed two to wrong. The third stays supported: the checker blocked a good bullet. The 7 released ones got no second look, and 7 of 7 still allows a true share as low as 65% (Wilson). Both sets of answers are in `results/`; `uv run part2_handcheck.py score` prints the final one.

### Cost and latency per briefing

| Request | Status | Bullets | Dropped | Cost | Time |
|---|---|---|---|---|---|
| VW | covered | 5 | 0 | 0.56 cents | 19 s |
| Hypo / Heta | partly covered | 4 | 1 | 1.46 cents | 44 s |
| Presidential election | covered | 5 | 0 | 1.18 cents | 26 s |
| ChatGPT | not covered | 0 | 0 | 0.20 cents | 8 s |
| Own: Panama Papers and Austria (in English) | partly covered | 3 | 2 | 1.03 cents | 20 s |
| Own: result of the Brexit vote (a trap) | not covered | 0 | 0 | 0.44 cents | 11 s |

The trap: every model knows the result, but the archive ends before the vote. The whole project, with all development, repeat and comparison runs, cost about 1 USD.

## Where it fails

**The check can remove the most important fact.** For VW, the agent opened `train-3834`, which says that VW used illegal software. But the writer put that fact into a bullet that cites `train-2126`, which only mentions manipulated emission values. The checker rejected it. The rewrite may only use the cited article, so the software disappeared. The briefing is marked "covered" and never says what VW did.

**Supported is not the same as current.** `train-6331` says 33,000 Austrian VW owners joined the collective claim, `train-6765` says 53,000. The dataset has no dates, so the agent cannot know which number is newer, and the checker accepts either one.

The agent's prompts were adjusted while looking at these six requests, so they are examples and not a test. Wording and status change a little from run to run.

## Tried and dropped

- **Linear SVM on words:** .858 in cross-validation, against .852 for the baseline and .863 for the improved model. It also gives no probability, which the topic filter needs.
- **Bullets of up to 40 words:** they became small paragraphs with several facts, and one wrong detail sank the whole bullet. Now it is one sentence each.
- **"Write in the language of the request" as a prompt rule only:** one German request came back with three English bullets. Now the model must name the language in a fixed field first, and code passes it on.

**With one more week:** let a rewrite switch to another opened article, choose the checker's thinking setting on new practice claims, find the date of each article, label German claims by hand to test the checker in the language it works in, check each fact of a bullet alone, and measure the search before adding embeddings. The second look has not been shown to help, so I would test that too.

## AI tools

- **Claude Code** wrote the code, the prompts, the tests and the practice claims.
- **Gemini 4 Neon** reviewed the code read-only and reported eight problems. Seven were fixed, for example a rejected bullet that could get a second try at the checker unchanged. The eighth, a cap that parallel calls can overshoot by less than a cent, is documented in the code.
- **How it was checked:** offline tests with a fake model for the limits, the rewrite rule and the failure cases, a full second run of Part 1 with identical numbers, the checker's metrics recomputed from the saved rows, and the cost log compared with OpenRouter's own figure. The labels of the practice claims were set by the AI and have not been checked by a person.
