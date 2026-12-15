r"""Lab 1.1 (STARTER) — build a chatbot, with and without conversation memory.

Run from the lab-1.1 folder:

    python starter/lab_1_1_chatbot_starter.py

Your job (see the Lab 1.1 walkthrough):

  - Steps 1-2: Implement build_no_history_respond().
    Create a chatbot with NO memory that sends only the current question to the model
    and does not retain earlier turns.
    
  - Step 3: Implement build_history_respond().
    Create a chatbot that retains the conversation history and sends the
    earlier successful turns together with the current question.

Compare the two implementations by running the same conversation twice:

1. Set USE_HISTORY = False and run the script. This sends only the
   current question to the model.
2. Stop the script, set USE_HISTORY = True, and run it again. This sends
   the earlier conversation turns together with the current question.
   
Do not continue the history-enabled conversation indefinitely. Stop after
completing the comparison and restart the script for a new test.

Use the same two-turn conversation in both runs:

    You: For this conversation, my fictional project is called Copper Kite.
    You: What is my fictional project called?
    
With history enabled, the model receives both turns. With history
disabled, the model receives only the second question and does not have
access to the earlier turn. 


  - Step 4: Probe the following failure modes through interaction: hallucinations,
    knowledge gaps, stale information, and inconsistent responses. 
    Responses may vary; the purpose is to observe and reflect on
    the model’s limitations.

Setup
-----

1. Open a terminal and move into the lab-1.1 folder:

       cd lab-1.1

2. Create the environment one time:

       python -m venv .venv

   Windows:
       .venv\Scripts\activate

   macOS/Linux:
       source .venv/bin/activate

3. Install the required packages:

   If requirements.txt is provided:

       pip install -r requirements.txt

   Otherwise, install them directly:

       pip install python-dotenv langchain-openai langchain-core

4. Use the OpenRouter API key provided for this course. Each learner
   receives an OpenRouter usage allowance of up to $25 for completing
   the labs.

   Create a file named ".env" directly inside the lab-1.1 folder:

       lab-1.1/.env

   Add this line to the file:

       OPENROUTER_API_KEY=sk-or-your-key-here

   Replace the placeholder with the key provided for this course.

   Alternatively, set the key in your shell:

   Windows:
       setx OPENROUTER_API_KEY sk-or-...

   macOS/Linux:
       export OPENROUTER_API_KEY=sk-or-...

5. This lab does not require a dataset; it sends requests directly to
   the language model.

6. The TODOs in the starter file are intentional. Implement them using
   the walkthrough. You may use the solution file for your first live
   check if you need to verify the expected behavior.

Running the lab
---------------

To run the starter:

       python starter/lab_1_1_chatbot_starter.py

To run the solution:

       python solution/lab_1_1_chatbot_solution.py

Sample conversation
-------------------

Run the following two-turn conversation in both history modes:

    You: For this conversation, my fictional project is called Copper Kite.
    You: What is my fictional project called?

With history enabled, the model receives both turns. With history
disabled, the model receives only the second question and does not have
access to the earlier turn.

Responses may vary. The purpose of this comparison is to observe how
conversation history affects the model’s response.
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

USE_HISTORY = True  # set False to run the no-memory version


def require_api_key() -> None:
    """Check that a usable OpenRouter API key is configured locally.
    This check does not verify remote model access."""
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
    """Minimal command-line chat loop: Reads input, prints response."""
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
    """Step 1–2: Return a `respond(user_input) -> str` with NO memory.

    TODO: return a callable that accepts a question and returns the reply text.
    Each request must include the system instruction and only the current question.
    Do not retain earlier turns.

    Delete the raise NotImplementedError line once your code works.
    """
    llm = make_llm()
    raise NotImplementedError(
        "Implement build_no_history_respond — see the TODO above."
    )

def build_history_respond():
    """Step 3: Return a `respond(user_input) -> str` that REMEMBERS the conversation.

    TODO: return a callable that accepts a question and returns the reply text.
    Each request must include the system instruction, earlier successful turns,
    and the current question using the provided message types.

    Retain successful replies for later questions. If a model call fails,
    leave the history unchanged and propagate the error. Each new callable
    must start a fresh conversation.

    Delete the raise NotImplementedError line once your code works.
    """
    llm = make_llm()
    raise NotImplementedError(
        "Implement build_history_respond — see the TODO above."
    )
    
def main():
    try:
        respond = (
            build_history_respond()
            if USE_HISTORY
            else build_no_history_respond()
        )
    except NotImplementedError as e:
        raise SystemExit(
            f"[exercise] {e} Use the solution for the first live check."
        ) from None

    print(
        f"Model: {LLM_MODEL} | "
        f"History: {'on' if USE_HISTORY else 'off'}"
    )

    chat_loop(respond)


if __name__ == "__main__":
    main()
