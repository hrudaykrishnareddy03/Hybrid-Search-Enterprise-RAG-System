import json
import re
import time

from config import EVAL_DATASET_PATH
from generation.chain import answer_question
from generation.llm import get_llm

FAITHFULNESS_PROMPT = """You are grading a RAG system.
Context:
{context}

Answer:
{answer}

Rate FAITHFULNESS from 1 to 5: are all claims in the answer supported by the context?
(5 = fully supported, 1 = mostly unsupported). Reply ONLY with JSON: {{"score": <int>, "reason": "<short>"}}"""

RELEVANCY_PROMPT = """You are grading a RAG system.
Question:
{question}

Answer:
{answer}

Rate ANSWER RELEVANCY from 1 to 5: does the answer directly address the question?
(5 = fully, 1 = not at all). Reply ONLY with JSON: {{"score": <int>, "reason": "<short>"}}"""


def judge(prompt):
    reply = get_llm().invoke(prompt).content
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        return int(json.loads(match.group(0))["score"])
    except Exception:
        return None


def run_rag_eval(pause_seconds=2):
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    faith_scores, rel_scores = [], []

    for item in dataset:
        result = answer_question(item["question"])
        context = "\n\n".join(result["contexts"])

        faith = judge(FAITHFULNESS_PROMPT.format(context=context, answer=result["answer"]))
        rel = judge(RELEVANCY_PROMPT.format(question=item["question"], answer=result["answer"]))

        print(f"- {item['question']}\n    faithfulness={faith} relevancy={rel}")
        if faith is not None:
            faith_scores.append(faith)
        if rel is not None:
            rel_scores.append(rel)
        time.sleep(pause_seconds)  # stay under free-tier rate limits

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print(f"\nAverage faithfulness: {avg(faith_scores):.2f} / 5")
    print(f"Average relevancy:    {avg(rel_scores):.2f} / 5")


if __name__ == "__main__":
    run_rag_eval()