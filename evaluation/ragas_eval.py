import asyncio
import json

from langchain_groq import ChatGroq
from ragas import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

from config import EVAL_DATASET_PATH, GROQ_API_KEY, GROQ_MODEL
from generation.chain import answer_question
from retrieval.embeddings import get_embedding_model

# The judge is a plain Groq model (not the fallback chain), plus your local embeddings.
judge_llm = LangchainLLMWrapper(ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY))
judge_embeddings = LangchainEmbeddingsWrapper(get_embedding_model())

faithfulness = Faithfulness()
faithfulness.llm = judge_llm

relevancy = ResponseRelevancy()
relevancy.llm = judge_llm
relevancy.embeddings = judge_embeddings


async def main():
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        questions = [item["question"] for item in json.load(f)]

    faith_scores, rel_scores = [], []

    for q in questions:
        result = answer_question(q)
        sample = SingleTurnSample(
            user_input=q,
            response=result["answer"],
            retrieved_contexts=result["contexts"],
        )
        try:
            faith = await faithfulness.single_turn_ascore(sample)
            rel = await relevancy.single_turn_ascore(sample)
        except Exception as e:
            print(f"- {q}\n    skipped: {e}")
            continue

        faith_scores.append(faith)
        rel_scores.append(rel)
        print(f"- {q}\n    faithfulness={faith:.2f}  relevancy={rel:.2f}")
        await asyncio.sleep(3)  # stay under free-tier rate limits

    if faith_scores:
        print(f"\nAverage faithfulness: {sum(faith_scores) / len(faith_scores):.2f}")
        print(f"Average relevancy:    {sum(rel_scores) / len(rel_scores):.2f}")
        print(f"({len(faith_scores)} of {len(questions)} questions scored)")


if __name__ == "__main__":
    asyncio.run(main())