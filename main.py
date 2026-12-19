import argparse


def main():
    parser = argparse.ArgumentParser(description="Hybrid Search Enterprise RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Load PDFs, chunk them and build the indexes")

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    ask.add_argument("--no-rerank", action="store_true")

    sub.add_parser("eval-retrieval", help="Compare dense / sparse / hybrid / rerank")
    sub.add_parser("eval-rag", help="LLM-judged faithfulness and relevancy")

    args = parser.parse_args()

    if args.command == "ingest":
        from ingestion.pipeline import run_ingestion
        run_ingestion()

    elif args.command == "ask":
        from generation.chain import answer_question
        result = answer_question(args.question, mode=args.mode, use_rerank=not args.no_rerank)
        print("\nANSWER:\n" + result["answer"])
        print("\nSOURCES:")
        for s in result["sources"]:
            page = f", p.{s['page']}" if s["page"] else ""
            print(f"  [{s['id']}] {s['source']}{page}")

    elif args.command == "eval-retrieval":
        from evaluation.retrieval_eval import run_retrieval_eval
        run_retrieval_eval()

    elif args.command == "eval-rag":
        from evaluation.rag_eval import run_rag_eval
        run_rag_eval()


if __name__ == "__main__":
    main()