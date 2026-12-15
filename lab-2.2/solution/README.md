# Lab 2.2 — Hybrid Retrieval: BM25 plus Vectors

Combine keyword and vector retrieval, normalize their scores, and inspect how
weights change the ranking. Hybrid search can recover useful evidence from either
side; it is not guaranteed to outperform both on every question.

```text
             ┌→ BM25 → up to 10 candidates (higher score is better) ─┐
question ────┤                                                       ├→ normalize
             └→ embed → Chroma → 10 neighbours (lower is nearer) ────┘
                    → weighted sum → top 4 emails → chat answer to verify
```

## Before you begin

Know functions, lists, dictionaries, basic classes, and the difference between a
keyword score and a vector distance. The guide below explains the fusion formula.
This package contains both retrieval implementations; no earlier lab is required
to run it.

## Pre-lab background

Spend **10–15 minutes** on these targeted readings:

1. [scikit-learn: MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
   — Read the introductory formula and first numerical example. Work out how
   `[2, 4, 6]` becomes `[0, 0.5, 1]`. Our lab implements this small operation
   directly; you do not need to install scikit-learn.
2. [Elastic: Linear retriever](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/retrievers/linear-retriever)
   — Read the weighted-sum formula, `rank_window_size`, and `minmax` normalizer.
   Connect candidate pools and weights to the diagram above. Skip server setup
   and Elasticsearch query syntax; this lab uses local Python and Chroma.

**Before coding:** why would adding a BM25 score of `8` directly to a vector
distance of `0.2` mix incompatible signals? Which direction must be reversed?

## Folder layout

Canvas provides separate **Starter** and **Solution** ZIP downloads. Both contain
the same README, requirements, and teaching data; the starter has TODOs and the
solution has the completed code. Either download can be set up independently.

Create a working folder named `Live_Guided_Virtual_Lab_2_2`. Extract the Starter
ZIP contents into `starter/`, or the Solution ZIP contents into `solution/`, inside
it. The layout below shows both downloads together. If extraction creates an extra
folder, move its contents so the scripts and data sit directly in the folders shown.

```text
Live_Guided_Virtual_Lab_2_2/
├── starter/
│   ├── README.md
│   ├── requirements.txt
│   ├── lab_2_2_hybrid_retrieval_starter.py  ← two TODO functions
│   └── detailedEmails/
└── solution/
    ├── README.md
    ├── requirements.txt
    ├── lab_2_2_hybrid_retrieval_solution.py
    └── detailedEmails/
```

## Setup and first run

**Python 3.11.x is recommended; these labs were tested with Python 3.11.9.**
Use a terminal and an editor. Arrange your downloaded folder(s)
as above. The setup files in either folder cover both versions. No files or
environment from another lab, Git installation, or GitHub account are required.

Open a terminal **inside `Live_Guided_Virtual_Lab_2_2/`**. On macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r starter/requirements.txt
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r starter/requirements.txt
```

If you downloaded only the Solution, use `solution/requirements.txt` instead of
`starter/requirements.txt` in the install command above; the files are identical.

Create `.env` in `Live_Guided_Virtual_Lab_2_2/`, alongside `starter/`
and `solution/` (not inside either one), with:

```text
OPENROUTER_API_KEY=sk-or-your-key-here
```

Replace the placeholder with your privately supplied course key.
If you have not received one, contact course support. The same course key can
be reused, but each downloaded lab has its own `.env`. The two defaults are
`openai/gpt-oss-120b` for answers and `openai/text-embedding-3-small` for embeddings.
Existing shell variables take precedence. Scripts find this lab's `.env`, supplied
emails, and cache independently of your terminal's working directory.

When returning, activate the existing environment using the command above;
there is no need to reinstall or recreate `.env`. Use `deactivate` before
switching to a different lab's environment.

**The first run sends all 7,894 supplied teaching emails to OpenRouter for
embedding and uses credits.** Internet access is required for installation,
indexing, and query embeddings as well as chat responses. Use the supplied
teaching data; do not substitute private emails. The downloads contain no prebuilt
index. Each lab builds its own; starter and solution within this lab share it.

**Example status:** the three questions in the table below were live-checked on
November 9, 2026, using the supplied emails, default models, and L2 index. The observations
below are examples to inspect, not guaranteed outcomes.

The commands below use the completed Solution. With only the Starter download,
you can run its script with `--preflight` to check access, then complete the TODOs
before using retrieval or chat. Download the Solution when you want to compare.

**Optional access check:** run this from the lab folder before indexing:

```bash
python solution/lab_2_2_hybrid_retrieval_solution.py --preflight
```

This makes one short chat call and one embedding call, without sending course
emails. It uses credits and checks access, not answer quality. It runs only when
you request `--preflight`; normal indexing and retrieval do not run it.

Then inspect evidence with the completed solution:

```bash
python solution/lab_2_2_hybrid_retrieval_solution.py --retrieve-only "Who requested the holiday pause for the government project?"
```

The first run prints `Building vector DB: embedding 7894 emails in batches` and
then `Indexed 7894 emails`. Allow time for the API batches to finish. Up to four
emails, their filenames, and their scores follow. This mode skips answer generation,
but still uses the embedding API for indexing and the query. It makes no chat calls.
Unlike Lab 1.2's local BM25 search,
it is not a free, offline check.

Then run the chat:

```bash
python solution/lab_2_2_hybrid_retrieval_solution.py
```

Ask `Who requested the holiday pause for the government project?`, compare the
answer and cited filenames with the retrieved evidence, then enter `exit`.
The original source to look for is `mail_12_09_14_1373.txt`: Amelia reports that
the agency liaison requested the pause. A model response is not sufficient
verification by itself.

The starter intentionally contains unfinished functions. Use the solution to
establish setup first, then implement the TODOs before running the starter:

```bash
python starter/lab_2_2_hybrid_retrieval_starter.py
```

## The data and saved index

Both `detailedEmails/` folders contain the same **7,894 text emails** from fictional
Precision Paperclip Inc., plus an original `.progress.json` ignored by the loader.
The files match the original Canvas download. This is the lab's teaching corpus,
not the separate capstone corpus.

The generated `chroma_db/` folder stores the email text, filenames, and vectors.
If it exists and is nonempty, the script loads it. Otherwise, it embeds the
emails and saves a new index. This avoids paying to embed the documents on every
run. Each vector question still needs an API call, and chat adds another call.

**To rebuild:** stop the script, remove or rename only `chroma_db/`, then rerun.
Do this after changing the email data or embedding model, or if the first build
was interrupted. The code does not detect those changes automatically. Rebuilding
uses credits; keep the original `detailedEmails/` folders. Changing only the chat
model does not require a rebuild.

This version uses the original squared L2 distance. If you previously built an
index with an earlier cosine version, rebuild once: loading an existing index
keeps its stored metric. An original L2 index needs no metric-related rebuild.

A custom email folder is optional; pass its absolute path after the script name.
It must contain the `.txt` files directly. Rebuild the index when switching folders.

## What is provided

| Piece | Purpose |
|---|---|
| `BaseRetriever` and `chat_loop()` | Format context, call the chat model, manage optional history, and handle interaction. |
| `get_embeddings()` and `build_or_load_db()` | Build or load the vector index using the default squared L2 distance. |
| `tokenize()` and `HybridRetriever.__init__` | Build a BM25 index in memory over the same corpus on each startup. |
| `_bm25_topk()` | Return matching emails ranked by keyword score, excluding documents with no shared query tokens. |
| `_vector_topk()` | Embed the question and return nearest emails with distances. |
| `retrievedContext()` | Turn the final ranking into labelled evidence for the chat model. |

A keyword score may be zero or negative for a genuine match in a tiny corpus;
lexical overlap is the filtering rule, not `score > 0`. Vector search has no
corresponding no-match test here: it still returns nearest neighbours for a
nonempty query. The source filename joins the two result lists.

## Your two TODO functions

### 1. `_normalize()`

Put the scores on a common zero-to-one scale while preserving their relative
ranking. When lower values are better, reverse that direction so the nearest
results receive the highest normalized scores. Empty input should produce no
scores; when all scores are equal, use the midpoint, 0.5, for each.

This makes scores comparable for the exercise. It does not measure confidence:
a weak candidate can still receive the highest normalized score in its pool.

### 2. `HybridRetriever.getTopK()`

Produce one ranking from keyword and vector evidence using the configured
weights. Consider candidates from both methods, including emails found by only
one. A missing contribution counts as zero; a method with zero weight should
not affect the results.

Return at most the requested number of results, each containing its filename,
email text, and ranking score, in that order. Better results should come first,
with larger scores representing better ranks. A blank question or a nonpositive
result count should produce no results.

Weights must be nonnegative, with at least one positive value. Keyword-only,
vector-only, and hybrid scores need not share units; compare their rankings
rather than their magnitudes.

Replace each TODO's intentional error with your implementation.

## Work through the fusion

This is a small, invented arithmetic example—not output from the email corpus.
BM25 proposes B, C, D; vectors propose A, B, C. Default weights are `0.5 / 0.5`.

| Email | BM25 raw | BM25 normalized | Vector distance | Vector normalized/inverted | Combined |
|---|---:|---:|---:|---:|---:|
| A | absent | 0 | 0.2 | 1 | 0.50 |
| B | 10 | 1 | 0.4 | 0.5 | 0.75 |
| C | 5 | 0.5 | 0.6 | 0 | 0.25 |
| D | 0 | 0 | absent | 0 | 0.00 |

B ranks first because both sides contribute. C still benefits from its keyword
score even though it is the farthest vector candidate. “Absent” is different
from a measured zero score. The minimum in a candidate pool also maps to zero,
so normalization can discard distinctions near the cutoff.

## Questions and comparisons

First use the default weights and `USE_HISTORY = False`. Inspect evidence with
`--retrieve-only "QUESTION"`, then ask the same question in chat.

| Exact question | What to verify |
|---|---|
| `Who requested the holiday pause for the government project?` | Look for the agency liaison in `mail_12_09_14_1373.txt`; verify the returned evidence and citation. |
| `What did Sofia Ramirez report about government project testing documents on Feb 10, 2015?` | Check date, document review, on-track status, and the proposed next-day review against `mail_02_10_15_1614.txt`, if retrieved. |
| `What is the serial number of the coffee machine at the fictional lunar base?` | If none of the retrieved emails supplies it, look for an acknowledgment of missing information rather than an invented number. |

In that check, hybrid retrieval found the supporting source for both factual
questions, and the answers cited those files correctly. The coffee-machine answer
acknowledged missing information. The Sofia answer omitted her proposed next-day
meeting, so check completeness as well as citation support. Compare this case with
Lab 2.1 at the same result count; it is not evidence that hybrid always wins.
Read the retrieved text and judge the answer separately.

For a retrieval comparison, run `government project seasonal shutdown` with
`--retrieve-only`. Change the two weight constants, save, and rerun:

| `WEIGHT_BM25 / WEIGHT_VECTOR` | Comparison |
|---|---|
| `1.0 / 0.0` | Keyword-only ranking. The saved index is still loaded at startup, but querying uses no embedding call. |
| `0.5 / 0.5` | Default hybrid ranking. |
| `0.0 / 1.0` | Vector-only ranking. |

Hold the question and result count fixed. Read the files to judge whether a
ranking change helped; do not conclude that a larger score means a better answer.
Restore `0.5 / 0.5` when finished. A first run still builds the vector index even
if the weight is zero, so use the solution's normal setup before this comparison.

### Explore limitations

Compare `government project holiday pause` with `government project seasonal shutdown`.
Did fusion retain the useful pause evidence from either side? A result absent
from both candidate pools cannot be recovered by changing weights. The pools,
normalization, and weights all affect the result.

In a local BM25-only check on the supplied files, the first wording ranked
`mail_12_09_14_1373.txt` first; the second wording did not return that email in
its top four. That establishes a keyword-ranking difference. Whether vectors
or fusion recover the relevant evidence remains an experiment to run and inspect.

Try `zzzxqvnotincorpus` in retrieval-only mode. BM25 contributes no matching
emails, but vectors still return neighbours, so hybrid may return results that
do not answer anything useful. Normalization does not turn weak evidence into
strong evidence, and an irrelevant result is not a reason to fabricate an answer.

For an optional live challenge, ask
`What was the status of the government project going into 2015?` Inspect dates
and whether the answer goes beyond the available evidence. A complete timeline
may need evidence outside the top four.

## Completion check

- Your two TODOs handle empty inputs, tied scores, inversion, and overlapping pools.
- You can calculate the worked example and explain the missing-side rule.
- You can compare keyword, vector, and hybrid rankings at the same result count.
- You can distinguish a retrieval miss, an unsupported synthesis, and a justified
  acknowledgment of missing information.

## History, time, and cost

`USE_HISTORY = False` is the default so each question uses its own retrieved
context. For an optional conversation experiment, set it to `True` in the file,
save, and restart. Earlier contexts and answers will then be sent again, which
can mask a retrieval miss and increase input usage. Retrieval still searches only
the latest question; history does not rewrite ambiguous follow-ups. An unrelated
newly retrieved email can still mislead the answer, so check follow-up citations. Restore
`False` and restart for independent comparisons.

Start with one retrieval inspection and one live answer. Document embeddings are
batched in groups of up to 128. Keep conversations short and restart for a fresh
comparison. Request timeouts, output limits, and retries use the client defaults;
this lab does not set a total runtime or spending limit. Check current
[embedding pricing](https://openrouter.ai/openai/text-embedding-3-small),
[chat pricing](https://openrouter.ai/openai/gpt-oss-120b), and your allowance before
repeated runs. Keep `.env` and generated caches out of shared ZIPs and Git.

## Transfer to your capstone

Use your own project data, parser and references to compare keyword, vector and
hybrid retrieval on the same questions. Keep fusion only if it improves evidence
selection for your task.

## Troubleshooting

| Symptom | Next step |
|---|---|
| Missing package or import | Activate this lab's environment and install the `requirements.txt` in your downloaded `starter/` or `solution/` folder. |
| Missing key/placeholder | Edit `.env` in this lab folder; make sure it is not named `.env.txt`. Both embedding and chat use the course OpenRouter key. |
| Authentication, credits, unavailable model | Check the account, exact model IDs, and provider status. Successful cache loading alone does not verify model access. |
| Changed data/model, or an interrupted first build | Stop the script, remove or rename only `chroma_db/`, and rerun to rebuild. |
| Missing/empty email folder | Match the folder layout above: each script needs its own adjacent `detailedEmails/`, or pass that data folder directly. |
| `[exercise]` message | Complete the indicated TODO; use the solution for setup checks. |
| Timeout during indexing | Check connection/provider status and the account allowance. If the build was interrupted, follow the cache recovery instructions before restarting. |
| Empty/truncated answer | Check the provider response and available credits; an empty reply is not a successful answer. |
| Unsupported answer or irrelevant citations | Read the retrieved text. Separate missing evidence from a poor synthesis of available evidence. |
