# Lab 2.1 — Vector Retrieval with Chroma and Embeddings

Build a retriever that searches for emails using embedding similarity. Compare
what it retrieves for exact terms and paraphrases, then check whether the model's
answer is supported by those emails. Semantic similarity can help with rewording;
it does not guarantee relevance or correct answers.

```text
first run: emails → Documents → embedding API → local Chroma index

question → embedding API → nearest emails → context + question → chat model
```

## Before you begin

You should be comfortable with functions, lists, basic classes, and the idea of
retrieval before generation. `BaseRetriever` provides the answering workflow;
`VectorRetriever` supplies the evidence. No earlier lab installation is needed.

## Pre-lab background

Spend **10–15 minutes** on these excerpts; use this lab's setup when coding.

1. [OpenRouter: Embeddings](https://openrouter.ai/docs/api_reference/embeddings)
   — Read the introduction and basic text-input example. Identify why an embedding
   response is a vector rather than an answer, and why documents and questions
   must use the same embedding model. Skip multimodal inputs for this lab.
2. [LangChain: Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
   — Skim “Running locally (with data persistence),” “Add items to vector store,”
   and “Similarity search with score.” Trace text, metadata, and returned results.
   Chroma runs locally here; no Chroma Cloud account is needed.

**Before coding:** which calls happen once during indexing, and which happen
for every question? Where is the source filename stored?

## Folder layout

Canvas provides separate **Starter** and **Solution** ZIP downloads. Both contain
the same README, requirements, and teaching data; the starter has TODOs and the
solution has the completed code. Either download can be set up independently.

Create a working folder named `Live_Guided_Virtual_Lab_2_1`. Extract the Starter
ZIP contents into `starter/`, or the Solution ZIP contents into `solution/`, inside
it. The layout below shows both downloads together. If extraction creates an extra
folder, move its contents so the scripts and data sit directly in the folders shown.

```text
Live_Guided_Virtual_Lab_2_1/
├── starter/
│   ├── README.md
│   ├── requirements.txt
│   ├── lab_2_1_vector_retrieval_starter.py  ← three TODO functions
│   └── detailedEmails/
└── solution/
    ├── README.md
    ├── requirements.txt
    ├── lab_2_1_vector_retrieval_solution.py
    └── detailedEmails/
```

## Setup and first run

**Python 3.11.x is recommended; these labs were tested with Python 3.11.9.**
Use a terminal and an editor. Arrange your downloaded folder(s)
as above. The setup files in either folder cover both versions. No files or
environment from another lab, Git installation, or GitHub account are required.

Open a terminal **inside `Live_Guided_Virtual_Lab_2_1/`**. On macOS/Linux:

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

Create `.env` in `Live_Guided_Virtual_Lab_2_1/`, alongside `starter/`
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
python solution/lab_2_1_vector_retrieval_solution.py --preflight
```

This makes one short chat call and one embedding call, without sending course
emails. It uses credits and checks access, not answer quality. It runs only when
you request `--preflight`; normal indexing and retrieval do not run it.

Then inspect evidence with the completed solution:

```bash
python solution/lab_2_1_vector_retrieval_solution.py --retrieve-only "Who requested the holiday pause for the government project?"
```

The first run prints `Building vector DB: embedding 7894 emails in batches` and
then `Indexed 7894 emails`. Allow time for the API batches to finish. Up to four
emails, their filenames, and their scores follow. This mode skips answer generation,
but still uses the embedding API for indexing and the query. It makes no chat calls.
Unlike Lab 1.2's local BM25 search,
it is not a free, offline check.

Then run the chat:

```bash
python solution/lab_2_1_vector_retrieval_solution.py
```

Ask `Who requested the holiday pause for the government project?`, compare the
answer and cited filenames with the retrieved evidence, then enter `exit`.
The original source to look for is `mail_12_09_14_1373.txt`: Amelia reports that
the agency liaison requested the pause. A model response is not sufficient
verification by itself.

The starter intentionally contains unfinished functions. Use the solution to
establish setup first, then implement the TODOs before running the starter:

```bash
python starter/lab_2_1_vector_retrieval_starter.py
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
| `BaseRetriever` | Formats evidence and questions, calls the chat model, and optionally maintains history. Failed turns are rolled back. |
| `chat_loop()` | Reads questions, handles empty input and exits, and distinguishes TODO messages from other errors. |
| `get_embeddings()` | Connects the separate embedding model through OpenRouter, sending text in bounded batches. |
| Saved-index loading in `build_or_load_db()` | Reuse the existing Chroma index; the build portion is your first TODO. |
| `main()` | Chooses the supplied corpus, loads/builds the index, and starts retrieval inspection or chat. |

The starter and solution share this scaffold; their intended implementation
functions are the only substantive differences.

## Your three TODO functions

### 1. `build_or_load_db()` — the build portion

Build a searchable vector index from the supplied emails, preserving each
email's full text and source filename. Keep the default squared L2 distance and
save the index for later reuse. Loading an existing index is already provided.

Each email is stored whole because these supplied emails are short. Larger
documents would need a separate chunking design. The filename connects a search
result to its original evidence.

The solution's index can be reused while implementing retrieval. That does not
exercise your build TODO: to check it, stop the script, rename the generated
index folder, and run your completed starter, allowing for the additional API cost.

### 2. `VectorRetriever.getTopK()`

Find up to the requested number of emails nearest to the question. Each result
must contain the source filename, full email text, and squared L2 distance, in that
order. Keep the results ordered from nearest to farthest. A blank question or a
nonpositive result count should produce no results.

### 3. `VectorRetriever.retrievedContext()`

Prepare one readable context block from the selected emails, using the retriever's
configured result count. Label each email with its filename and separate the
entries clearly so an answer's citations can be checked. Labels do not guarantee
that the model follows its instructions.

Replace each TODO's intentional error with your implementation.

## Understanding the distance

This lab keeps Chroma's **default squared L2 distance**, as in the original code.
Do not infer the metric from the word “score.” See the
[Chroma distance configuration](https://docs.trychroma.com/docs/collections/configure).

```text
squared L2 distance = sum((a[i] − b[i])²)
```

Lower distance means nearer vectors. For an illustrative query vector `[1, 0]`,
distances to `[1, 0]`, `[1, 1]`, and `[0, 1]` are `0`, `1`, and `2`. These are toy
coordinates, not measurements of the actual emails. The real model uses many more
dimensions; individual axes are not named topics.

Chroma uses approximate nearest-neighbour search. A close vector is not proof of
factual support, and the nearest four emails need not contain an answer. This lab
has no relevance threshold: even a nonsense question can return neighbours.
BM25 scores point the other way—higher ranks first—which matters for Lab 2.2.

## Questions and evidence to inspect

Use `--retrieve-only "QUESTION"` to inspect the same question before asking the
chatbot. The default is four emails; avoid comparing to another retriever with a
different `k` and attributing every difference to its algorithm.

| Exact question | What to verify |
|---|---|
| `Who requested the holiday pause for the government project?` | Look for `mail_12_09_14_1373.txt`; distinguish the agency liaison who requested the pause from Amelia who sent the email. |
| `What did Sofia Ramirez report about government project testing documents on Feb 10, 2015?` | Check the date and content of `mail_02_10_15_1614.txt`, if retrieved: completed document review, on-track status, proposed next-day final review. |
| `What is the serial number of the coffee machine at the fictional lunar base?` | If the retrieved emails omit it, the answer should acknowledge that gap rather than invent a number. This is not proof of absence from the entire corpus. |

In that check, the holiday-pause answer correctly cited the agency liaison, and
the coffee-machine answer acknowledged missing information. The Sofia question
did **not** retrieve `mail_02_10_15_1614.txt` in its top four, and the model said
the supplied context could not answer it. That is a retrieval miss even though
the answer handled the missing evidence appropriately. The Lab 2.2 hybrid run
retrieved that source and answered the same question correctly; compare your
own evidence before drawing a conclusion about either method.

### Explore limitations

Compare these searches with the retrieval-only command:

- `government project holiday pause`
- `government project seasonal shutdown`

Inspect the filenames and content, not just the distances. Did both find the same
pause confirmation? A semantic retriever can still miss relevant evidence.
Also try `zzzxqvnotincorpus`: observe that nearest neighbours can be returned even
when they are not useful. Do not interpret their presence as a valid answer.

For a broader optional challenge, ask
`What was the status of the government project going into 2015?` Check whether the
retrieved emails establish the status at that time, rather than merely describing
later activity. Record the actual response and classify the issue as retrieval,
synthesis, or an appropriate acknowledgment of insufficient information.

## Completion check

- Your three TODOs work, including the cold-build path when tested.
- You can distinguish document embedding, query embedding, and chat generation.
- You can trace an answer to the returned source filenames and text.
- You can explain why lower distance does not guarantee a correct answer.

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

With your own project data, parser and verified references, compare semantic
retrieval against a keyword baseline. Choose it for a demonstrated need; a nearby
passage is not necessarily supporting evidence.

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
