# Lab 1.1 — Chatbot Memory and Model Limitations

## Overview

In this lab, you will compare two command-line chatbots:

1. A chatbot without conversation memory, which sends only the current question.
2. A chatbot with conversation memory, which resends earlier conversation turns.

You will also explore hallucinations, knowledge gaps, stale information, and
inconsistent responses.

Memory in this lab means resending messages with each request. It does not mean
training the model or saving a conversation to disk. Restarting the script
starts a new conversation.

## Folder structure

Keep the files in this structure:

```text
lab-1.1/
├── .env
├── starter/
│   ├── README.md
│   ├── requirements.txt
│   └── lab_1_1_chatbot_starter.py
└── solution/
    ├── README.md
    ├── requirements.txt
    └── lab_1_1_chatbot_solution.py
```

## Before you begin

Use Python 3.11.9, a terminal, and an editor. You should be able to define a
Python function and work with lists. The nested `respond()` function is a
closure because it retains access to the model and conversation history created
by its enclosing function.

This lab has no dataset. Internet access and the OpenRouter API key provided
for this course are required.

## Setup

Open a terminal in the lab root:

```bash
cd lab-1.1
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

Install the dependencies from the folder you are using. Open a terminal in
either the `starter/` or `solution/` folder—the folder that contains this
README and its `requirements.txt` file—and run:

```bash
python -m pip install -r requirements.txt
```

Create `.env` directly inside the lab root, next to `starter/` and `solution/`:

```text
OPENROUTER_API_KEY=sk-or-your-key-here
```

Replace the placeholder with the OpenRouter API key provided for this course.
Each learner receives an OpenRouter usage allowance of up to $25 for completing
the labs. Do not share or upload the `.env` file.

The scripts read this root-level `.env` file even when they are launched from
the `starter/` or `solution/` folder. Existing shell variables take precedence.

## First live check

Run the completed solution from the lab root:

```bash
python solution/lab_1_1_chatbot_solution.py
```

Enter:

```text
Reply with one short greeting.
exit
```

A nonempty response confirms that the environment, API key, and model
connection are working.

## Starter tasks

Work in:

```text
starter/lab_1_1_chatbot_starter.py
```

Complete these two TODO functions:

### `build_no_history_respond()`

Return a callable that sends the system instruction and only the current
question. Earlier turns must not affect later requests.

### `build_history_respond()`

Return a callable that retains the conversation for its lifetime. Each request
must include the system instruction, earlier successful human and assistant
messages, and the current question. If a model call fails, leave the history
unchanged. Each new callable must start a fresh conversation.

The solution file contains completed reference implementations.

## Compare the behavior

In the starter file, set:

```python
USE_HISTORY = False
```

Run:

```bash
python starter/lab_1_1_chatbot_starter.py
```

Enter:

```text
For this conversation, my fictional project is called Copper Kite.
What is my fictional project called?
exit
```

Next, change:

```python
USE_HISTORY = False
```

to:

```python
USE_HISTORY = True
```

Save the file, restart the script, and enter the same two-turn conversation.
With history disabled, only the second question is sent. With history enabled,
both turns are sent. Responses may vary; evaluate the information available to
the model rather than requiring an exact answer.

Do not continue the history-enabled conversation indefinitely. Stop after
completing the comparison and restart the script for a new test.

## Explore model limitations

Run short experiments in fresh sessions using fictional, public, or synthetic
examples only. Do not enter confidential, proprietary, personal, or sensitive
information.

Explore:

- Hallucination: ask about a fictional historical event or invention.
- Knowledge gaps: ask about private company information not provided to the model.
- Stale information: ask about a very recent event or current status.
- Inconsistency: ask the same factual question twice using different wording.

Record one example of the memory comparison and one observed model limitation.
Note whether the model acknowledged uncertainty appropriately.

## Cost and usage guidance

The history-enabled chatbot resends the accumulated conversation with each
request. Longer conversations can therefore increase input tokens and cost.

- Keep test conversations short.
- Exit and restart the script for a new test.
- Follow the course’s OpenRouter usage allowance.
- Never use personal or confidential information as test data.

## Expected result

You should be able to explain that a no-history chatbot treats each turn
independently, while a history-enabled chatbot can use earlier messages to
interpret follow-up questions. Conversation history improves context but does
not provide new facts or guarantee accuracy.

## Troubleshooting

If `OPENROUTER_API_KEY` is not detected, confirm that:

- the file is named `.env`, not `.env.txt`;
- `.env` is directly inside `lab-1.1`;
- the course-provided key is entered correctly; and
- the Python 3.11.9 virtual environment is active.

If a package is missing, activate the environment and run the appropriate
folder-specific command again:

```bash
python -m pip install -r starter/requirements.txt
```

The model used by both scripts is:

```text
openai/gpt-oss-120b
```
