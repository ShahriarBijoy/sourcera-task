# Topic classifier and checked news briefings

Part 1 gives German news articles one of nine topics. Part 2 is an agent that answers a newsroom question from 10,273 of these articles in 3 to 5 bullets, and checks every bullet against the article it cites.

## How to run

Works on macOS, Linux and Windows. You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets the right Python, and an OpenRouter key for Part 2.

```bash
git clone https://github.com/ShahriarBijoy/sourcera-task.git && cd sourcera-task
cp .env.example .env            # then put your OPENROUTER_API_KEY into .env

uv run part1_topics.py          # Part 1: 10 to 15 minutes, needs no key
uv run part2_briefings.py       # Part 2: the six requests, about 5 cents
```

To ask your own question: `uv run part2_briefings.py "Your question"`

<details>
<summary>Other commands, and how to run it with pip</summary>

| Command | What it does |
|---|---|
| `uv run pytest` | 53 tests, no key and no internet needed |
| `uv run part1_options.py` | compares the classifiers, about 10 minutes |
| `uv run part2_search_options.py` | compares BM25, embeddings and hybrid search, about 15 cents |
| `uv run part2_checker.py` | tests the checker, about 4 cents. Needs an `HF_TOKEN` in `.env` and the accepted terms of [LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) |
| `uv run part2_checker.py practice` | runs the 40 practice claims for the checker prompt |
| `uv run part2_handcheck.py` | builds the page for the hand check, and `score` after it counts my answers |

With pip you need Python 3.12 or 3.13. Write `python` instead of `uv run`, and `python -m pytest` for the tests.

```bash
python3.12 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Full runs overwrite the saved files in `results/`. `git checkout results` brings them back. Model calls stop at 1 USD in total, and `PROJECT_CAP_USD` in `.env` changes that.

</details>

## The graph

```mermaid
flowchart LR
    S([Request]) --> R["<b>Research</b><br/>Claude Haiku picks<br/>searches and articles"]
    R <--> T["<b>Tools</b><br/>search_archive<br/>get_article"]
    R --> D["<b>Draft</b><br/>3 to 5 bullets"]
    D -. "a part is missing:<br/>look once more" .-> R
    D --> C{"<b>check_claim</b><br/>GPT-6 Luna"}
    C -- "rejected" --> W["<b>Rewrite</b><br/>once per bullet"]
    W --> C
    C -- "supported, or<br/>rejected twice and dropped" --> E([JSON briefing])
    D -- "nothing found" --> E
```

State: the request, the opened articles, every version of every bullet with its check, and what is still missing.

**What is free and what is fixed.** The model chooses what to search and read, because the right search words are not known in advance: the six requests needed between 2 and 7 searches. The check is a fixed step. `check_claim` is not in the model's tool list, code calls it for every bullet, so the model cannot skip it. Writer and checker come from two companies, because a model can miss its own mistake twice.

**Why LangGraph.** The flow has two loops, one jump back and a step that must always run. A ready-made agent is one free loop, where the check would be a tool the model can forget. LangGraph lets me write the flow down as nodes and edges and test the paths with a fake model. Plain Python would also work, but I would have to write the routing and the state handling myself.

**Why these limits.** Whichever limit is reached first ends the research, and the agent writes from what it has opened. Each limit has its own test.

| Limit | Most used in the six runs | Why this number |
|---|---|---|
| 8 rounds | 7 | Research took up to 5 rounds, and a second look for a missing part usually 3 more |
| 20 tool calls | 11 | One round can hold many calls, so rounds alone do not stop a flood of searches |
| 9 articles | 6 | The prompt asks for 3 to 6, which leaves 3 for the second look |
| 5 cents | 1.5 | More than three times the most expensive run, so one broken run costs little of the 5 USD key |

These were starting values that I checked against the runs, I did not test others. Rounds are the tightest: 5 of 45 runs during development used all 8.

### How Part 1 helps Part 2

The agent can limit a search to one topic. An article is then hidden only if the classifier is at least 70% sure that it belongs to another topic. In cross-validation it is right 95% of the time above that line and 63% below it, so articles it is unsure about stay in the results. The agent used this in 1 of its 28 searches.

## Results

### Part 1: classifier

The final model gets 89% of the 1,028 test articles right. Brackets are 95% bootstrap intervals.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Always the biggest topic | .031 | .163 |
| Baseline: TF-IDF words, logistic regression | .882 [.861, .901] | .875 [.855, .895] |
| **Final: the same, plus word pieces of 3 to 5 letters** | **.897 [.876, .915]** | **.893 [.874, .911]** |

F1 per topic. The most common mistake is International read as Panorama (14 of 151).

| Sport | Web | Kultur | Wissenschaft | Inland | Etat | Wirtschaft | International | Panorama |
|---|---|---|---|---|---|---|---|---|
| .99 | .93 | .92 | .92 | .87 | .87 | .87 | .87 | .84 |

### Why logistic regression and not an SVM

Macro-F1 in 5-fold cross-validation on the training split:

| Classifier | Words | Words and pieces |
|---|---|---|
| **Logistic regression** | .852 | **.863** |
| Linear SVM | .858 | .866 |
| SVM with calibration | .860 | .869 |
| Naive Bayes | .840 | |
| Nearest neighbours | .823 | |

The agent needs a confidence for its search filter. Logistic regression gives one directly, while an SVM needs an extra calibration step. The calibrated SVM with pieces is .006 better, but compared with the baseline it changes two things at once, and the task allowed one improvement.

### Part 2: why BM25, and what I would use in production

While I was studying this topic, I was curious whether embeddings would find more. So I tried both, and the two together, on 50 requests. The table shows the share of the useful articles that each search found, with 6 results per search:

| | BM25 (used here) | Embeddings (BGE-M3) | Hybrid: both together |
|---|---|---|---|
| **Three short German searches, like my agent** | **86%** | 81% | 85% |
| One question in German | 73% | 74% | 74% |
| One question in English | 35% | **73%** | 68% |
| English questions with nothing useful found | 21 of 50 | 0 of 50 | 1 of 50 |

For this agent I see no clear difference, because it turns every request into short German searches. So I kept the simplest one.

**In production I would definitely use hybrid search with embeddings.** The reason: people will also ask in other languages, and BM25 alone found nothing useful for 21 of the 50 English questions.

<details>
<summary>How I tested this</summary>

Claude Haiku wrote the requests from 50 random articles. GPT-6 Luna scored the 2,020 articles that any search found, without knowing which search found them. No person checked these scores. A second embedder, Qwen3-Embedding-8B, gave the same picture. The code is in `part2_search_options.py`, the requests and scores are in `results/search_options.json`. A second run moved the shares by less than one point.

</details>

### Part 2: checker

The checker catches about two of three false claims. The 100 claims from the task hold only 8 false ones, too few to measure that. So I added a balanced sample: all 57 false claims of the same subset and 57 true ones.

| | Task sample<br/>(8 false, 92 true) | Balanced sample<br/>(57 false, 57 true) |
|---|---|---|
| **False claims caught** | 5 of 8 | **37 of 57 (65%)** [.52, .76] |
| True claims blocked by mistake | 16 of 92 (17%) | 7 of 57 (12%) |
| **Accuracy of my checker** | 81% | **76%** |
| For comparison: no checker, approve everything | 92% | 50% |

The first row matters most to an editor, because a false claim that gets through is printed. The last row only shows how many claims in each sample are true. On the task sample my checker scores below it, because it blocks 16 true claims, but approving everything catches no false claim at all.

Answers vary a little: three repeats on the task sample blocked 17, 14 and 12 true ones. A bigger checker, GPT-6.2 Sol, caught 40 of the 57 at 17 times the cost, so I kept the small one.

### Hand check of 10 bullets

| The checker | I found them right | I found them wrong |
|---|---|---|
| released 7 | 7 | 0 |
| rejected 3 | 1 | 2 |

The checker caught both wrong bullets and blocked one good one. On my first, blind pass I marked all 10 as right. I changed two after a second look, with the checker's reasons and Claude's reading in front of me.

## Cost and latency per briefing

| Request | Result | Bullets | Dropped | Cost | Time |
|---|---|---|---|---|---|
| VW emissions scandal | covered | 5 | 0 | 0.6 cents | 19 s |
| Hypo and Heta | partly covered | 4 | 1 | 1.5 cents | 44 s |
| Presidential election | covered | 5 | 0 | 1.2 cents | 26 s |
| ChatGPT in newsrooms | not covered | 0 | 0 | 0.2 cents | 8 s |
| Mine: Panama Papers and Austria | partly covered | 3 | 2 | 1.0 cents | 20 s |
| Mine: Brexit result, not in the archive | not covered | 0 | 0 | 0.4 cents | 11 s |

All model calls for this project cost about 1.65 USD, and 0.65 USD of that was the search comparison. I improved the prompts while looking at these six requests, so they are examples and not a test.

## Where the agent fails

It can lose the most important fact. For the VW request the agent opened the article about the illegal software, but cited a different one:

```mermaid
flowchart LR
    A["<b>Opened two articles</b><br/>train-3834: illegal software<br/>train-2126: 363,000 cars"] --> B["<b>First bullet</b><br/>says software,<br/>cites train-2126"]
    B --> C{"<b>check_claim</b><br/>not in<br/>train-2126"}
    C -- "rejected" --> D["<b>Rewrite</b><br/>sees only train-2126,<br/>software is gone"]
```

The released bullet only speaks of 363,000 cars with "manipulated emission values", and the briefing never mentions the software. Its status is still "covered". The checker was right to reject the bullet. The mistake is in my design: a rewrite cannot switch to the article that has the fact. It does not happen every time: a later run cited the right article and kept the software.

## Tried and dropped, and one more week

I dropped the other classifiers above, and bullets of up to 40 words. One wrong detail sank a whole long bullet, so now each bullet is one sentence.

With one more week I would:

1. Let a rewrite cite another opened article. That would fix the VW case.
2. Find the date of each article. Two articles give 33,000 and 53,000 VW owners in the same claim, and the agent cannot tell which is newer.
3. Label German claims by hand. The checker was tested in English, but most bullets are German.
4. Check each fact in a bullet separately, to catch more than 37 of 57.
5. Add embeddings next to BM25 (hybrid search), so that an English question finds its articles without being turned into German first.

## AI tools

Claude Code wrote the code and I directed it. Agents worked in parallel: one built and tested the checker while another built the classifier and the briefing agent. For the classifier I had five options compared on the same folds: logistic regression, SVM, SVM with calibration, naive Bayes and nearest neighbours.

Gemini 4 Neon, a model from another company, reviewed what Claude had written. It reported eight problems. Seven were fixed. I left the last one: calls that are already running can pass the spending cap by less than a cent.

I checked the output with 53 automatic tests, a second full run of Part 1 that gave the same numbers, and the hand check above. The 40 practice claims for tuning the checker prompt were written and labelled by AI.

## How long it took

Around 2 hours. Afterwards I tested more options locally: the full classifier comparison, the search comparison, repeat runs of the checker and a bigger checker model.
