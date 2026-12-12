from knowledge.knowledge_graph import KnowledgeGraph


def main():
    graph = KnowledgeGraph()

    # Create test concepts.
    python_node = graph.add_node(
        "Python",
        "programming_language"
    )

    programming_node = graph.add_node(
        "Programming Language",
        "concept"
    )

    application_node = graph.add_node(
        "Application Development",
        "domain"
    )

    # Create relationships.
    graph.add_relationship(
        "Python",
        "type",
        "Programming Language"
    )

    graph.add_relationship(
        "Python",
        "used_for",
        "Application Development"
    )

    # Verify node retrieval.
    python = graph.get_node("Python")

    # Verify relationships.
    relationships = graph.get_relationships("Python")

    # Verify search.
    search_result = graph.search("Python")

    print("Python node:", python is not None)
    print("Relationships:", len(relationships))
    print(
        "Search nodes:",
        len(search_result["nodes"])
    )
    print(
        "Search relationships:",
        len(search_result["relationships"])
    )

    checks = [
        python is not None,
        len(relationships) >= 2,
        len(search_result["nodes"]) >= 1,
        len(search_result["relationships"]) >= 1,
    ]

    if all(checks):
        print("\nKnowledge Graph Test: PASS")
    else:
        raise SystemExit(
            "\nKnowledge Graph Test: FAIL"
        )


if __name__ == "__main__":
    main()