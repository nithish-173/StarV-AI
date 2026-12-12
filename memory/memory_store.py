import json
from pathlib import Path


class MemoryStore:

    def __init__(self):
        self.memory_file = Path(__file__).parent / "memory.json"
        self.memory = self._load_memory()

    def _load_memory(self):
        if not self.memory_file.exists():
            return {}

        with open(self.memory_file, "r", encoding="utf-8") as file:
            return json.load(file)

    def save_memory(self, key, value):
        self.memory[key] = value

        with open(self.memory_file, "w", encoding="utf-8") as file:
            json.dump(
                self.memory,
                file,
                indent=4,
                ensure_ascii=False
            )

    def get_memory(self, key):
        return self.memory.get(key)

    def delete_memory(self, key):
        if key in self.memory:
            del self.memory[key]

            with open(self.memory_file, "w", encoding="utf-8") as file:
                json.dump(
                    self.memory,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

    def get_all_memory(self):
        return self.memory


if __name__ == "__main__":

    memory = MemoryStore()

    memory.save_memory(
        "test",
        "StarV memory system is working."
    )

    print("Memory:", memory.get_memory("test"))
    print("MEMORY STORE: WORKING")