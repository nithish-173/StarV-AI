from knowledge.rag_engine import RAGEngine


def main():
    rag = RAGEngine()

    query = "What is RAM?"

    result = rag.retrieve(query)

    print("Query:", result["query"])
    print("Knowledge results:", len(result["knowledge"]))
    print("Memory results:", len(result["memory"]))

    context = rag.build_context(query)

    print("Context created:", bool(context))

    if (
        isinstance(context, dict)
        and "query" in context
        and "knowledge" in context
        and "memory" in context
    ):
        print("\nRAG Retrieval Test: PASS")
    else:
        raise SystemExit("\nRAG Retrieval Test: FAIL")


if __name__ == "__main__":
    main()