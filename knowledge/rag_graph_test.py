from knowledge.rag_graph_engine import RAGGraphEngine


def main():
    engine = RAGGraphEngine()

    # The Knowledge Graph test already created
    # Python-related nodes and relationships.
    query = "Python"

    result = engine.retrieve(query)

    context = engine.build_context(query)

    print("Query:", result["query"])
    print("Knowledge:", len(result["knowledge"]))
    print("Memory:", len(result["memory"]))
    print("Graph nodes:", len(result["graph"]["nodes"]))
    print(
        "Graph relationships:",
        len(result["graph"]["relationships"])
    )

    required_keys = [
        "query",
        "knowledge",
        "memory",
        "graph_nodes",
        "graph_relationships",
    ]

    checks = [
        all(key in context for key in required_keys),
        len(context["graph_nodes"]) >= 1,
        len(context["graph_relationships"]) >= 1,
    ]

    if all(checks):
        print("\nRAG + Knowledge Graph Test: PASS")
    else:
        raise SystemExit(
            "\nRAG + Knowledge Graph Test: FAIL"
        )


if __name__ == "__main__":
    main()