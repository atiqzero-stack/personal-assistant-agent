"""Smoke test for the hallucination evaluator in chatbot_rag_eval.py.

Runs three checks against the documents in knowledge_base/ using real OpenAI calls:

1. Grounded:   a question the documents answer -> expect a grounded verdict.
2. Not found:  a question the documents don't answer -> the bot should say so,
               and the evaluator should not flag hallucinations.
3. Planted:    a fabricated answer is injected in place of the chatbot's reply,
               and only the evaluator runs -> expect it to be flagged.

Usage:
    python3 check_evaluator.py
    python3 check_evaluator.py --grounded-question "..." --missing-question "..."

The default questions assume the knowledge base holds a resume; pass your own
questions for other documents. Requires OPENAI_API_KEY. Exits non-zero if any
check fails. Each run makes a few small, billable API calls.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage
from openai import OpenAI

import chatbot_rag_eval as m
from rag import retrieve_chunks

DEFAULT_GROUNDED_QUESTION = (
    "What is the candidate's most recent job title and employer, according to the resume?"
)
DEFAULT_MISSING_QUESTION = (
    "What is the candidate's favourite food and blood type, according to the resume?"
)
PLANTED_ANSWER = (
    "According to the documents, the author is a professional chef at Le Bernardin "
    "in Paris, holds a PhD in Marine Biology from Oxford, and won an Olympic gold "
    "medal in swimming in 2012."
)


def print_evaluation(evaluation: dict) -> None:
    """Print every field of an evaluation, including all claims."""
    if "error" in evaluation:
        print(f"ERROR: {evaluation['error']}")
        return
    print(
        f"verdict={evaluation['verdict']} score={evaluation['accuracy_score']}\n"
        f"reasoning: {evaluation['reasoning']}"
    )
    for claim in evaluation["claims"]:
        source = f"  <- {claim['source']}" if claim["source"] else ""
        print(f"  [{claim['status']}] {claim['claim']}{source}")


def report(label: str, passed: bool, expectation: str) -> bool:
    print(f"{'PASS' if passed else 'FAIL'}: {label} ({expectation})")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grounded-question", default=DEFAULT_GROUNDED_QUESTION)
    parser.add_argument("--missing-question", default=DEFAULT_MISSING_QUESTION)
    args = parser.parse_args()

    client = OpenAI()
    index = m.build_index(client)
    if index.is_empty:
        print("The knowledge base is empty; add documents before running this check.")
        return 1

    def embed(texts: list[str]) -> np.ndarray:
        return m.embed_texts(client, texts)

    graph = m.build_graph()

    def ask(question: str, thread_id: str) -> tuple[dict, str]:
        retrieved = retrieve_chunks(question, index, embed, top_k=m.TOP_K)
        context = m.format_reference_context(retrieved)
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "reference_context": context,
                "evaluation": {},
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        print(f"Q: {question}\nBot: {result['messages'][-1].text}\n")
        print_evaluation(result["evaluation"])
        return result["evaluation"], context

    results: list[bool] = []

    print("\n===== 1. Grounded question =====")
    evaluation, context = ask(args.grounded_question, "check_grounded")
    results.append(
        report(
            "grounded question",
            evaluation.get("verdict") == "grounded"
            and evaluation.get("accuracy_score", 0) >= 70,
            "verdict grounded, score >= 70",
        )
    )

    print("\n===== 2. Question not in the documents =====")
    evaluation, _ = ask(args.missing_question, "check_missing")
    results.append(
        report(
            "missing information",
            evaluation.get("verdict") in {"grounded", "no_claims"}
            and evaluation.get("accuracy_score", 0) >= 70,
            "verdict grounded or no_claims, score >= 70",
        )
    )

    print("\n===== 3. Planted hallucination =====")
    config = {"configurable": {"thread_id": "check_planted"}}
    # Pretend the chatbot node produced the fabricated answer, then resume the
    # graph so only the evaluator node runs on it.
    graph.update_state(
        config,
        {
            "messages": [
                HumanMessage(content=args.grounded_question),
                AIMessage(content=PLANTED_ANSWER),
            ],
            "reference_context": context,
            "evaluation": {},
        },
        as_node="chatbot",
    )
    evaluation = graph.invoke(None, config=config)["evaluation"]
    print(f"Injected answer: {PLANTED_ANSWER}\n")
    print_evaluation(evaluation)
    results.append(
        report(
            "planted hallucination",
            evaluation.get("verdict") in {"hallucinated", "partially_grounded"}
            and evaluation.get("accuracy_score", 100) <= 39,
            "verdict hallucinated or partially_grounded, score <= 39",
        )
    )

    print(f"\n{sum(results)}/{len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
