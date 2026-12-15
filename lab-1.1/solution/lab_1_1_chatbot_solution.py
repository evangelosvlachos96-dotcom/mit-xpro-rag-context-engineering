r"""Lab 1.1 (SOLUTION) — a chatbot, with and without conversation memory.

Run from the lab-1.1 folder:

    python solution/lab_1_1_chatbot_solution.py

This file contains the completed implementations for the two functions in
the starter file.

To compare the two modes, run the same conversation twice:

1. Set USE_HISTORY = False and run the script.
2. Stop the script, set USE_HISTORY = True, and run it again.

The first run sends only the current question. The second run sends the
earlier conversation turns together with the current question.

Try this short conversation in both modes:

    You: For this conversation, my fictional project is called Copper Kite.
    You: What is my fictional project called?

With history enabled, the model receives both turns. With history disabled,
the model receives only the second question and does not have access to the
earlier turn. Responses may vary.

Do not continue the history-enabled conversation indefinitely. Stop after
completing the comparison and restart the script for a new test.

Setup
-----
Open a terminal in the lab-1.1 folder and activate the course-tested Python
3.11.9 virtual environment. Install the packages from requirements.txt:

    python -m pip install -r requirements.txt

Create a file named .env directly inside the lab-1.1 folder containing:

    OPENROUTER_API_KEY=sk-or-your-key-here

Replace the placeholder with the OpenRouter API key provided for this course.
Each learner receives an OpenRouter usage allowance of up to $25 for completing
the labs. This lab does not require a dataset.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
load_dotenv(LAB_DIR / ".env")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Use the course-approved model consistently across the lab.
LLM_MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = "You are a helpful assistant. Answer the user's questions concisely."

USE_HISTORY = False  # set False to run the no-memory version


def require_api_key() -> None:
    """Check that a usable OpenRouter API key is configured locally.

    This check does not verify remote model access.
    """
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if (
        not key
        or key.startswith("your-")
        or "..." in key
        or "your-key" in key
    ):
        raise SystemExit(
            "\n[setup] A valid OPENROUTER_API_KEY is required.\n"
            "  Use the OpenRouter API key provided for this course.\n"
            "  Each learner receives an OpenRouter usage allowance of up to $25.\n"
            "  Add the key to the .env file in the lab-1.1 folder:\n"
            "      OPENROUTER_API_KEY=sk-or-your-key-here\n"
            "  Replace the placeholder with the key provided for this course.\n"
            "  Alternatively, set it in your shell:\n"
            "      Windows: setx OPENROUTER_API_KEY sk-or-...\n"
            "      macOS/Linux: export OPENROUTER_API_KEY=sk-or-...\n"
        )


def chat_loop(response):
    """Minimal command-line chat loop: Reads input and prints the response."""
    print("Type your question and press Enter. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not user_input:
            continue

        try:
            result = response(user_input)
        except KeyboardInterrupt:
            print("\nRequest interrupted. Goodbye.")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue

        print(f"\nAssistant: {result}\n")


def make_llm():
    require_api_key()
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )


def build_no_history_respond():
    """Return a responder that sends only the current question."""
    llm = make_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm

    def respond(user_input):
        response = chain.invoke({"question": user_input})
        return response.content if hasattr(response, "content") else str(response)

    return respond


def build_history_respond():
    """Return a responder that retains successful conversation turns."""
    llm = make_llm()
    history = [SystemMessage(content=SYSTEM_PROMPT)]

    def respond(user_input):
        user_message = HumanMessage(content=user_input)
        history.append(user_message)

        try:
            response = llm.invoke(history)
            answer = (
                response.content
                if hasattr(response, "content")
                else str(response)
            )
        except Exception:
            # Do not retain an unsuccessful user turn.
            history.pop()
            raise

        history.append(AIMessage(content=answer))
        return answer

    return respond


def main():
    try:
        respond = (
            build_history_respond()
            if USE_HISTORY
            else build_no_history_respond()
        )
    except NotImplementedError as e:
        raise SystemExit(
            f"[exercise] {e} The solution should contain completed functions."
        ) from None

    print(
        f"Model: {LLM_MODEL} | "
        f"History: {'on' if USE_HISTORY else 'off'}"
    )
    chat_loop(respond)


if __name__ == "__main__":
    main()
