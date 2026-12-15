# Lab 1.2 — Keyword Retrieval with BM25

## Overview

In this lab, you will build and evaluate a keyword-based retrieval system over
a collection of company email files. The system uses BM25 to identify emails
that best match a question and passes the retrieved context to a language
model.

You will implement:

1. `tokenize()` — converts text into lowercase searchable tokens and removes
   stopwords.
2. `Bm25Retriever.getTopK()` — ranks the most relevant emails.
3. `Bm25Retriever.retrievedContext()` — formats the retrieved emails for the
   language model.

The lab demonstrates that retrieval can help ground a model’s response, but
keyword retrieval may miss information when a question uses paraphrases or
terms that do not appear in the source emails.

## Folder structure

Keep the files in this structure:

```text
lab-1.2/
├── starter/
│   ├── README.md
│   ├── requirements.txt
│   ├── lab_1_2_keyword_retrieval_starter.py
│   └── detailedEmails/
│       ├── mail_01.txt
│       ├── mail_02.txt
│       └── ...
└── solution/
    ├── README.md
    ├── requirements.txt
    └── lab_1_2_keyword_retrieval_solution.py
```

The `detailedEmails/` folder is included **only in `starter/`**. The solution
does not contain a second copy of the corpus. When running the solution, pass
`starter/detailedEmails/` explicitly so that both versions use the same email
files.

Create the `.env` file in the Lab 1.2 folder that contains the `starter/` and
`solution/` folders. Both scripts use this file for the course-provided API key.

## Before you begin

Use Python 3.11.9, a terminal, and an editor. You should be familiar with
Python functions, classes, lists, tuples, strings, and reading text files from
a directory.

The email corpus should contain synthetic or course-approved content. Do not
add confidential, proprietary, personal, or sensitive email data.

## Setup

Open a terminal in the Lab 1.2 root:

```bash
cd lab-1.2
```

Create and activate a Python 3.11.9 virtual environment.

On macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the requirements for the version you are using. Run these commands
from the Lab 1.2 root.

For the starter:

```bash
python -m pip install -r starter/requirements.txt
```

For the solution:

```bash
python -m pip install -r solution/requirements.txt
```

Create `.env` directly inside the `lab-1.2/` root folder:

```text
OPENROUTER_API_KEY=sk-or-your-key-here
```

Replace the placeholder with the OpenRouter API key provided for this course.
Each learner receives an OpenRouter usage allowance of up to $25 for completing
the labs. Do not share or upload the `.env` file.

The scripts read this `.env` file. Existing shell variables take precedence.

## Preflight check with the solution

Before modifying the starter, run the completed solution from the Lab 1.2 root
and pass the corpus located inside the starter folder:

```bash
python solution/lab_1_2_keyword_retrieval_solution.py starter/detailedEmails
```

You should see a message similar to:

```text
Indexed <number> emails.
Model: openai/gpt-oss-120b | History: off
Chat over the email DB. Type your question; 'exit'/'quit' to stop.
```

Ask one short question whose answer can be verified in the provided email
corpus. Inspect the retrieved email filenames and content to confirm that the
supporting evidence is present.

For example:

```text
What was the status of the government project in early 2015?
```

The supporting emails indicate that preparation, documentation review, and
testing activities were underway and that progress was reported as on track.
Base the answer on the retrieved email evidence rather than on the model’s
response alone. Then enter `exit`.

## What is provided

The following components are provided in the starter and solution files:

| Component | Purpose |
|---|---|
| `BaseRetriever` | Provides the language-model query flow and optional conversation-history support. |
| `chat_loop()` | Reads questions, prints answers, and handles exit commands and interruptions. |
| `_STOPWORDS` | Provides the stopword set used by the tokenizer. |
| `BM25Okapi` | Provides BM25 scoring over the tokenized email documents. |
| `TOP_K` | Sets the default maximum number of retrieved emails. |

The course-approved model is:

```text
openai/gpt-oss-120b
```

## Starter implementation tasks

Work in:

```text
starter/lab_1_2_keyword_retrieval_starter.py
```

Complete these three TODOs:

### 1. Implement `tokenize()`

Lowercase the input, extract alphanumeric tokens, remove words in
`_STOPWORDS`, and return the remaining tokens. Use the same tokenizer for
documents and queries.

### 2. Implement `Bm25Retriever.getTopK()`

Tokenize the query, calculate BM25 scores, keep documents sharing at least one
searchable query token, rank them by score, and return at most `k` results as:

```text
(filename, content, score)
```

Return an empty list when the query has no searchable terms, no documents match,
or `k` is nonpositive.

### 3. Implement `Bm25Retriever.retrievedContext()`

Call `getTopK()` using the configured value of `TOP_K`. Include the complete
email content, label each email with its filename in square brackets, and
separate emails with visible dividers.

Remove each intentional `NotImplementedError` after completing the
corresponding function.

## Test keyword retrieval

Run the completed starter from the Lab 1.2 root and pass the corpus located in
the starter folder:

```bash
python starter/lab_1_2_keyword_retrieval_starter.py starter/detailedEmails
```

The default is independent retrieval (`USE_HISTORY = False`) so that earlier
questions do not mask a retrieval miss.

### Government-project question

```text
What was the status of the government project in early 2015?
```

Inspect the retrieved emails. They should support an answer that preparation,
documentation review, and testing activities were underway and that progress
was reported as on track. Do not assume an answer that is not supported by the
retrieved email evidence.

### People and discussion question

```text
Who was involved in discussions about restarting the government project?
```

Check whether the response identifies people or roles mentioned in the
retrieved emails.

### Unsupported question

```text
What is the CEO's home phone number?
```

If the information is not in the emails, the assistant should say that the
provided emails do not contain enough information. It should not guess or use
outside knowledge.

### Unrelated question

```text
What is the capital of France?
```

The assistant should avoid answering because the question is unrelated to the
email corpus.

## What to observe

Record:

1. Which email files were retrieved for each question.
2. Whether the retrieved emails contained enough information to answer the
   question.
3. Whether the answer stayed within the retrieved context.
4. What happened when query terms were not present in the emails.
5. One example where keyword retrieval might fail because the query uses a
   paraphrase rather than the same terms as the source document.

## Cost and usage guidance

BM25 ranking happens locally, but each question sends the retrieved email
context to the language model. Longer emails or a larger `TOP_K` can increase
input tokens and cost.

- Keep test questions concise.
- Use the independent-question mode for retrieval testing.
- Do not continue a history-enabled conversation indefinitely.
- Exit and restart the script when beginning a new test.
- Follow the course’s OpenRouter usage allowance.
- Never use confidential or personal information.

## Expected result

You should be able to explain that:

- BM25 ranks emails using shared keywords;
- keyword retrieval is effective for exact-term matches;
- keyword retrieval may miss paraphrases or synonyms;
- retrieved context must be inspected before accepting a generated answer; and
- a grounded assistant should acknowledge when the emails do not contain enough
  information.

## Troubleshooting

### Email folder not found

Confirm that the starter corpus exists at:

```text
lab-1.2/starter/detailedEmails/
```

When running the solution, pass the starter corpus explicitly:

```bash
python solution/lab_1_2_keyword_retrieval_solution.py starter/detailedEmails
```

### No `.txt` email files found

Confirm that `starter/detailedEmails/` contains one or more `.txt` files
directly inside the folder.

### API key or model error

Confirm that `.env` is located at `lab-1.2/.env`, contains the course-provided
key, and that the model ID is `openai/gpt-oss-120b`.

### Package or import error

Activate the intended virtual environment and install the requirements for the
version you are using. Run the command from the Lab 1.2 root.

For the starter:

```bash
python -m pip install -r starter/requirements.txt
```

For the solution:

```bash
python -m pip install -r solution/requirements.txt
```
