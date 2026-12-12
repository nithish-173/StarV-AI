import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.llm_tokenizer import StarVByteBPETokenizer
from ai_core.starv_llm import StarVLLM, StarVLLMConfig


MODEL_OUTPUT_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v1.pt"
TOKENIZER_OUTPUT_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v1_tokenizer.json"

KNOWLEDGE_PATH = PROJECT_ROOT / "knowledge" / "knowledge.json"
LESSONS_DIR = PROJECT_ROOT / "learning" / "dataset" / "lessons"
CANDIDATE_V2_PATH = (
    PROJECT_ROOT / "learning" / "dataset" / "training_data_candidate_v2.jsonl"
)
TRAINING_DATA_PATH = PROJECT_ROOT / "learning" / "dataset" / "training_data.jsonl"


def _add_pair(pairs, seen, prompt, answer):
    prompt = " ".join(str(prompt).strip().split())
    answer = " ".join(str(answer).strip().split())
    if not prompt or not answer:
        return
    key = (prompt.lower(), answer.lower())
    if key not in seen:
        seen.add(key)
        pairs.append((prompt, answer))


def _load_knowledge_pairs(pairs, seen):
    if not KNOWLEDGE_PATH.is_file():
        return
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as file:
        knowledge = json.load(file)

    for concept, data in knowledge.items():
        description = (data.get("description") or "").strip()
        examples = [str(x).strip() for x in data.get("examples", []) if str(x).strip()]
        if description:
            _add_pair(pairs, seen, f"What is {concept}?", description)
            _add_pair(pairs, seen, f"Explain {concept}.", description)
            _add_pair(pairs, seen, f"Define {concept}.", description)
            _add_pair(pairs, seen, concept, description)
            _add_pair(
                pairs,
                seen,
                f"[Previous context]\nUser: Tell me about {concept}.\nAI: {description}\n[End context]\nUser question: Explain that more simply.",
                f"In simple terms, {concept} means: {description}",
            )
        if examples:
            ex_text = ", ".join(examples)
            _add_pair(
                pairs,
                seen,
                f"Give examples of {concept}.",
                f"Examples of {concept} include: {ex_text}.",
            )


def _load_lesson_pairs(pairs, seen):
    if not LESSONS_DIR.is_dir():
        return
    for lesson_file in sorted(LESSONS_DIR.glob("*.json")):
        with lesson_file.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        lesson = payload.get("lesson", {})
        subject = lesson.get("subject", "")
        title = lesson.get("title", "")
        objectives = lesson.get("learning_objectives", [])
        if subject and objectives:
            _add_pair(
                pairs,
                seen,
                f"What will I learn in {subject}?",
                f"{title}: " + "; ".join(objectives) + ".",
            )

        for concept in lesson.get("concepts", []):
            name = (concept.get("name") or "").strip()
            desc = (concept.get("description") or "").strip()
            if name and desc:
                _add_pair(pairs, seen, f"What is {name}?", desc)
                _add_pair(pairs, seen, f"Tell me about {name}.", desc)

        for item in lesson.get("practice_questions", []):
            q = item.get("question", "")
            a = item.get("answer", "")
            _add_pair(pairs, seen, q, a)

        test_block = lesson.get("test", {})
        for item in test_block.get("questions", []):
            q = item.get("question", "")
            a = item.get("answer", "")
            _add_pair(pairs, seen, q, a)


def _load_jsonl_pairs(jsonl_path, pairs, seen):
    if not jsonl_path.is_file():
        return
    with jsonl_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = record.get("text", "")
            if "Question:" in text and "\nAnswer:" in text:
                q_part, a_part = text.split("\nAnswer:", 1)
                question = q_part.replace("Question:", "", 1).strip()
                answer = a_part.strip()
                _add_pair(pairs, seen, question, answer)
            elif "Concept:" in text and "\nDescription:" in text:
                c_part, d_part = text.split("\nDescription:", 1)
                concept = c_part.replace("Concept:", "", 1).strip()
                desc = d_part.strip()
                _add_pair(pairs, seen, f"What is {concept}?", desc)
            elif "Concept:" in text and "\nExamples:" in text:
                c_part, e_part = text.split("\nExamples:", 1)
                concept = c_part.replace("Concept:", "", 1).strip()
                ex = e_part.strip()
                _add_pair(
                    pairs,
                    seen,
                    f"What are some examples of {concept}?",
                    f"Examples of {concept} include {ex}.",
                )


def _load_core_assistant_pairs(pairs, seen):
    core_qa = [
        (
            "Who are you?",
            "I am StarV Personal-AI, your local-first AI assistant designed to answer questions, manage knowledge and memory, and execute approved tasks safely.",
        ),
        (
            "What can you do?",
            "I can answer questions from local knowledge and my local LLM, remember facts, run permission-checked file, code, and device actions, and perform web research when enabled.",
        ),
        (
            "What is StarV?",
            "StarV is a local-first AI assistant and multi-device orchestration platform with strict security permissions, checkpointed task execution, and Eco-AI telemetry.",
        ),
        (
            "How do approvals work?",
            "Action plans require explicit user approval and pass SecurityManager and PermissionManager checks before execution.",
        ),
        (
            "How does memory work?",
            "StarV organizes memory into working, episodic, semantic, procedural, and preferences categories scoped by owner and agent.",
        ),
        (
            "What is Eco-AI?",
            "Eco-AI monitors CPU, RAM, GPU engine activity, CPU package energy, battery rate, and estimated water footprint with completeness reporting.",
        ),
        (
            "What is binary?",
            "Binary is a base-2 number system using only 0 and 1 to represent all data and instructions inside a computer.",
        ),
        (
            "What is a bit and a byte?",
            "A bit is a single binary digit (0 or 1), and a byte is a group of 8 bits.",
        ),
        (
            "What is an algorithm?",
            "An algorithm is a finite, step-by-step procedure for solving a problem or performing a computation.",
        ),
        (
            "What is a function in programming?",
            "A function is a reusable named block of code that accepts inputs, performs a task, and can return an output.",
        ),
        (
            "What is a variable in programming?",
            "A variable is a named storage location in memory that holds a value which can change during program execution.",
        ),
        (
            "What is a loop in programming?",
            "A loop repeatedly executes a block of code while a condition remains true or across items in a sequence.",
        ),
        (
            "What is Python?",
            "Python is a high-level, interpreted programming language known for readability, dynamic typing, and rich libraries.",
        ),
        (
            "What is JavaScript?",
            "JavaScript is a high-level programming language used primarily for interactive web interfaces and full-stack applications.",
        ),
        (
            "What is an API?",
            "An API (Application Programming Interface) defines structured endpoints or contracts that allow software components to communicate.",
        ),
        (
            "What is HTTP?",
            "HTTP (Hypertext Transfer Protocol) is the request-response protocol used for transferring data on the web.",
        ),
        (
            "What is a database?",
            "A database is an organized collection of structured data stored and queried reliably, such as SQLite or PostgreSQL.",
        ),
        (
            "What is debugging?",
            "Debugging is the process of locating, reproducing, and fixing defects or unexpected behavior in software.",
        ),
        (
            "What is version control?",
            "Version control, such as Git, tracks source code changes over time so developers can inspect history and collaborate safely.",
        ),
        (
            "What is encryption?",
            "Encryption transforms readable data into ciphertext using a key so only authorized parties can decrypt and read it.",
        ),
        (
            "What is machine learning?",
            "Machine learning trains statistical models on data so they can recognize patterns and make predictions without explicit rule coding.",
        ),
        (
            "What is a Transformer model?",
            "A Transformer is a neural network architecture that uses self-attention to model relationships across tokens in parallel.",
        ),
        (
            "What is a Large Language Model?",
            "A Large Language Model (LLM) is a Transformer-based neural network trained to predict and generate coherent language from context.",
        ),
        (
            "How can I stay safe when automating tasks?",
            "Keep risky security permissions disabled unless needed, review every execution plan before approving, and verify results.",
        ),
        (
            "Explain that simply.",
            "Please share the topic you want simplified, and I will break it down into clear, concise steps.",
        ),
        (
            "Help me.",
            "Sure! Tell me what question you have or which task you would like to prepare.",
        ),
        (
            "Good job.",
            "Thank you! Let me know what you would like to work on next.",
        ),
        (
            "What is 2 + 2?",
            "2 + 2 equals 4.",
        ),
    ]
    for q, a in core_qa:
        _add_pair(pairs, seen, q, a)


def build_training_corpus():
    pairs = []
    seen = set()
    _load_core_assistant_pairs(pairs, seen)
    _load_knowledge_pairs(pairs, seen)
    _load_lesson_pairs(pairs, seen)
    _load_jsonl_pairs(CANDIDATE_V2_PATH, pairs, seen)
    _load_jsonl_pairs(TRAINING_DATA_PATH, pairs, seen)
    return pairs


class StarVChatDataset(Dataset):
    """Encodes (prompt, answer) pairs with loss masking on prompt tokens."""

    def __init__(self, pairs, tokenizer, max_length=256):
        self.samples = []
        eos_id = tokenizer.vocab["<EOS>"]

        for prompt, answer in pairs:
            prefix_text = tokenizer.format_chat(prompt)
            prefix_ids = tokenizer.encode(prefix_text, add_bos=True, add_eos=False)
            answer_ids = tokenizer.encode(answer, add_bos=False, add_eos=False) + [eos_id]

            full_ids = prefix_ids + answer_ids
            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]
                if full_ids[-1] != eos_id:
                    full_ids[-1] = eos_id

            if len(full_ids) < 3:
                continue

            input_ids = full_ids[:-1]
            target_ids = full_ids[1:]
            prompt_target_cutoff = max(0, len(prefix_ids) - 1)
            loss_mask = [idx >= prompt_target_cutoff for idx in range(len(target_ids))]

            if any(loss_mask):
                self.samples.append((input_ids, target_ids, loss_mask))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def _collate_batch(batch, pad_id=0):
    max_len = max(len(item[0]) for item in batch)
    input_batch = []
    target_batch = []
    mask_batch = []

    for input_ids, target_ids, loss_mask in batch:
        pad_len = max_len - len(input_ids)
        input_batch.append(input_ids + [pad_id] * pad_len)
        target_batch.append(target_ids + [pad_id] * pad_len)
        mask_batch.append(loss_mask + [False] * pad_len)

    return (
        torch.tensor(input_batch, dtype=torch.long),
        torch.tensor(target_batch, dtype=torch.long),
        torch.tensor(mask_batch, dtype=torch.bool),
    )


def train_starv_llm(
    epochs=22,
    batch_size=16,
    learning_rate=8e-4,
    target_vocab_size=1024,
    seed=42,
):
    random.seed(seed)
    torch.manual_seed(seed)

    pairs = build_training_corpus()
    if not pairs:
        raise RuntimeError("Training corpus is empty.")

    corpus_texts = [
        f"<USER>{prompt}\n<ASSISTANT>{answer}" for prompt, answer in pairs
    ]

    tokenizer = StarVByteBPETokenizer()
    tokenizer.train(corpus_texts, target_vocab_size=target_vocab_size, min_frequency=2)

    config = StarVLLMConfig(
        vocab_size=len(tokenizer.vocab),
        context_length=512,
        embedding_size=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=768,
        dropout=0.05,
    )

    device = torch.device("cpu")
    model = StarVLLM(config).to(device)
    dataset = StarVChatDataset(pairs, tokenizer, max_length=256)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_batch(b, pad_id=tokenizer.vocab["<PAD>"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=learning_rate * 0.08,
    )
    criterion = nn.CrossEntropyLoss()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Corpus pairs: {len(pairs)} | Encoded samples: {len(dataset)}")
    print(f"Tokenizer vocab size: {len(tokenizer.vocab)} | Merges: {len(tokenizer.merges)}")
    print(f"StarVLLM parameters: {param_count:,}")

    model.train()
    history = []
    start_time = time.time()

    for epoch in range(epochs):
        total_loss = 0.0
        total_tokens = 0

        for input_ids, target_ids, loss_mask in loader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            loss_mask = loss_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            selected_logits = logits[loss_mask]
            selected_targets = target_ids[loss_mask]

            loss = criterion(selected_logits, selected_targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss encountered during training.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            tok_count = selected_targets.numel()
            total_loss += loss.item() * tok_count
            total_tokens += tok_count

        mean_loss = total_loss / max(total_tokens, 1)
        history.append(mean_loss)
        if (epoch + 1) % 4 == 0 or epoch == 0 or epoch == epochs - 1:
            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch + 1:02d}/{epochs:02d} | "
                f"Loss: {mean_loss:.4f} | "
                f"Elapsed: {elapsed:.1f}s"
            )

    tokenizer.save(TOKENIZER_OUTPUT_PATH)
    checkpoint = {
        "architecture": "StarVLLM",
        "version": 1,
        "config": config.to_dict(),
        "model_state": model.state_dict(),
        "tokenizer_file": TOKENIZER_OUTPUT_PATH.name,
        "vocab_size": len(tokenizer.vocab),
        "parameter_count": param_count,
        "training_pairs": len(pairs),
        "epochs": epochs,
        "final_loss": history[-1],
        "loss_history": history,
    }

    temp_path = MODEL_OUTPUT_PATH.with_suffix(".pt.tmp")
    torch.save(checkpoint, temp_path)
    temp_path.replace(MODEL_OUTPUT_PATH)

    print(f"Saved model: {MODEL_OUTPUT_PATH} ({MODEL_OUTPUT_PATH.stat().st_size:,} bytes)")
    print(
        f"Saved tokenizer: {TOKENIZER_OUTPUT_PATH} "
        f"({TOKENIZER_OUTPUT_PATH.stat().st_size:,} bytes)"
    )
    return checkpoint


if __name__ == "__main__":
    train_starv_llm()
