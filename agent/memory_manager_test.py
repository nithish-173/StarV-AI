from pathlib import Path
from tempfile import TemporaryDirectory

from memory.memory_manager import MemoryManager


def main():
    with TemporaryDirectory(prefix="personal_ai_memory_test_") as temp_dir:
        test_memory = MemoryManager(memory_dir=Path(temp_dir))

        working = test_memory.add(
            "working",
            "Current task: test multi-type memory",
            {"source": "test"},
        )
        test_memory.add("episodic", "Completed a memory architecture test")
        test_memory.add("semantic", "Python is a programming language")
        test_memory.add(
            "procedural",
            "Run tests before integrating new components",
        )
        preferences = test_memory.add(
            "preferences",
            "User prefers step-by-step project development",
        )

        print("Memory types:", test_memory.summary())

        search_results = test_memory.search("semantic", "Python programming")
        latest = test_memory.latest("working", 1)
        forgotten = test_memory.forget("preferences", preferences["id"])

        print("Search:", len(search_results))
        print("Latest:", len(latest))
        print("Forget:", forgotten)

        expected_counts = {
            "working": 1,
            "episodic": 1,
            "semantic": 1,
            "procedural": 1,
            "preferences": 0,
        }

        success = (
            test_memory.summary() == expected_counts
            and len(search_results) == 1
            and len(latest) == 1
            and forgotten is True
            and working["id"] == 1
        )

        if not success:
            raise SystemExit("Multi-Type Memory Test: FAIL")

    print("Multi-Type Memory Test: PASS")


if __name__ == "__main__":
    main()