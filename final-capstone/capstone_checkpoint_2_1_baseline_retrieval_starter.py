
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from datetime import datetime

import pymupdf
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

PDF_DIR = ROOT / "research-paper-navigator" / "ResearchPapers"
RESULTS_DIR = ROOT / "research-paper-navigator" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 450
CHUNK_OVERLAP = 80
TOP_K = 5

MODEL = "openai/gpt-5.4-mini"
BASE_URL = "https://openrouter.ai/api/v1"

QUERIES = [
    "What is program synthesis and how are programs generated from specifications?",
    "How does program sketching use partial programs, holes and constraints?",
    "How are input-output examples used to learn or synthesize programs?",
    "What role do machine learning and neural networks play in program synthesis?",
    "What are the main challenges and limitations of automated program synthesis?"
]


# --------------------------------------------------
# PDF extraction
# --------------------------------------------------

def extract_pdfs():
    documents = []

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_path in pdf_files:
        try:
            pdf = pymupdf.open(pdf_path)

            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append({
                    "document": pdf_path.name,
                    "page": page_index + 1,
                    "text": text
                })

            pdf.close()

        except Exception as error:
            print(f"Could not read {pdf_path.name}: {error}")

    return documents


# --------------------------------------------------
# Text cleaning and chunking
# --------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def create_chunks(documents):
    chunks = []

    for document in documents:
        words = document["text"].split()

        start = 0

        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))

            chunk_text = " ".join(words[start:end])

            if len(tokenize(chunk_text)) >= 10:
                chunks.append({
                    "id": f"chunk_{len(chunks) + 1}",
                    "document": document["document"],
                    "page": document["page"],
                    "text": chunk_text
                })

            if end == len(words):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# BM25 retrieval
# --------------------------------------------------

class ResearchRetriever:

    def __init__(self, chunks):
        self.chunks = chunks

        self.tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query, k=TOP_K):
        query_tokens = tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        ranked = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True
        )

        results = []

        for index, score in ranked[:k]:
            if score <= 0:
                continue

            results.append({
                **self.chunks[index],
                "score": round(float(score), 4)
            })

        return results


# --------------------------------------------------
# Optional LLM answer generation
# --------------------------------------------------

def create_llm():
    load_dotenv(ROOT / ".env")

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        print("No API key found. Retrieval will run without LLM answers.")
        return None

    return ChatOpenAI(
        model=MODEL,
        temperature=0.2,
        api_key=api_key,
        base_url=BASE_URL
    )


def generate_answer(llm, query, results):
    if llm is None:
        return "LLM answer skipped. See retrieved evidence."

    context = "\n\n".join(
        f"[{r['document']}, page {r['page']}]\n"
        f"{r['text'][:2500]}"
        for r in results
    )

    messages = [
        SystemMessage(
            content=(
                "Answer using only the supplied research-paper excerpts. "
                "Cite the filename and page number for each important claim. "
                "If evidence is insufficient, explicitly say so."
            )
        ),
        HumanMessage(
            content=f"Research excerpts:\n{context}\n\nQuestion: {query}"
        )
    ]

    return llm.invoke(messages).content


# --------------------------------------------------
# Save results
# --------------------------------------------------

def save_chunks(chunks):
    path = RESULTS_DIR / "indexed_chunks.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def save_results(results):
    path = RESULTS_DIR / "retrieval_results.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("=" * 65)
    print("RESEARCH PAPER NAVIGATOR")
    print("Checkpoint 2.1 - Real PDF BM25 Baseline")
    print("=" * 65)

    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF directory not found: {PDF_DIR}")

    documents = extract_pdfs()

    print(f"Extracted pages: {len(documents)}")

    if not documents:
        raise RuntimeError("No readable PDF pages were extracted.")

    chunks = create_chunks(documents)

    print(f"Created chunks: {len(chunks)}")

    if not chunks:
        raise RuntimeError("No searchable text chunks were created.")

    retriever = ResearchRetriever(chunks)

    save_chunks(chunks)

    llm = create_llm()

    all_results = []

    for index, query in enumerate(QUERIES, 1):

        print("\n" + "=" * 65)
        print(f"QUERY {index}: {query}")

        retrieved = retriever.retrieve(query)

        for result in retrieved:
            print(
                f"\nScore: {result['score']}"
                f"\nDocument: {result['document']}"
                f"\nPage: {result['page']}"
                f"\nText: {result['text'][:400]}..."
            )

        answer = generate_answer(llm, query, retrieved)

        print("\nANSWER:")
        print(answer)

        all_results.append({
            "query": query,
            "retrieved": retrieved,
            "answer": answer
        })

    save_results(all_results)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "pdf_count": len(list(PDF_DIR.rglob("*.pdf"))),
        "extracted_pages": len(documents),
        "chunk_count": len(chunks),
        "retrieval_method": "BM25",
        "top_k": TOP_K,
        "queries": len(QUERIES)
    }

    with (RESULTS_DIR / "run_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 65)
    print("BASELINE EXECUTION COMPLETED")
    print(f"Results saved in: {RESULTS_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
