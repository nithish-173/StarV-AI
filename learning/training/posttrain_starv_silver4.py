import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_silver_v4_2 import StarVSilver4Config, StarVSilver4LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.posttrain_starv_brain import (
    NATURAL_CONVERSATION_TRAIN_PAIRS,
    encode_sft_pairs,
    normalize_prompt,
)
from learning.training.posttrain_starv_silver import SILVER_EXTRA_TRAIN_PAIRS
from learning.training.posttrain_starv_silver2 import SILVER2_GOOGLE_QA_PAIRS
from learning.training.posttrain_starv_silver3 import SILVER3_MULTIDOMAIN_QA_PAIRS
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

SILVER4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
SILVER4_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_pretrained.pt"
SILVER4_FINAL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2.pt"
SILVER4_CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_conv_train.jsonl"
SILVER4_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_heldout.jsonl"
SILVER4_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_2_report.json"

# Version 4.2 ('Starv Silver-4', 500,000 Word IDs / 5 Lakhs) Fine-Tuning Dataset
SILVER4_MULTIDOMAIN_QA_PAIRS = [
    (
        "Which model version are you?",
        "I am Starv Silver-4, Version 4.2 of StarV AI, running 500,000 word IDs (5 Lakhs) across English, Tamil, Tanglish, Programming Languages, Google all-concepts, and General Knowledge.",
    ),
    (
        "Tell me about Starv Silver-4.",
        "Starv Silver-4 is StarV Version 4.2 built on 500,000 word IDs to connect words accurately into coherent sentences and paragraphs, understand user questions, and respond naturally across multiple languages and coding domains.",
    ),
    (
        "How does Starv Silver-4 connect words into paragraphs?",
        "Starv Silver-4 learns contextual word order, subject-verb-object flow, causal connectors, and code structure across English, Tamil, Tanglish, and programming tokens so replies form complete meaningful sentences.",
    ),
    (
        "What Google Cloud and AI technologies belong to the Google ecosystem?",
        "Google spans Gemini models, Vertex AI, AI Studio, TensorFlow, JAX, TPU hardware, Google Kubernetes Engine, Cloud Run, Cloud Spanner, BigQuery, Pub/Sub, Firebase, Android Kotlin Compose, Chrome V8, Maps, and Workspace.",
    ),
    (
        "Explain Cloud Run, GKE, Pub/Sub, and BigQuery together.",
        "Cloud Run scales stateless containers from zero, GKE orchestrates microservice clusters, Pub/Sub buffers asynchronous event streams, and BigQuery runs fast serverless SQL analytics across petabyte tables.",
    ),
    (
        "How do Firebase and Cloud Storage protect user data cleanly?",
        "Firebase enforces per-user OAuth rules on Firestore queries while Cloud Storage applies uniform IAM policies, encryption at rest, and lifecycle governance.",
    ),
    (
        "What does JAX provide for machine learning engineering?",
        "JAX compiles pure Python array functions with XLA using automatic differentiation, vectorized vmap transforms, and parallel sharding across accelerators.",
    ),
    (
        "வணக்கம்! Starv Silver-4 பற்றி சொல்லுங்கள்.",
        "வணக்கம்! நான் Starv Silver-4 (பதிப்பு 4.2). 5 லட்சம் சொல்-அடையாளங்களுடன் தமிழ், ஆங்கிலம், தங்க்ளிஷ், நிரலாக்க மொழிகள் மற்றும் கூகுள் தொழில்நுட்பக் கருத்துகளில் தெளிவான பதில்கள் வழங்கத் தயாராக இருக்கிறேன்.",
    ),
    (
        "தமிழ் எழுத்துக்களைச் சரியாகப் படித்து எழுதுவது எப்படி?",
        "முதலில் 12 உயிரெழுத்துக்களையும் 18 மெய்யெழுத்துக்களையும் கற்றுக்கொண்டு, குறில் நெடில் ஒலி அளவுகளுடனும் புள்ளி மற்றும் உயிர்மெய் குறியீடுகளுடனும் இணைத்தால் 247 தமிழ் எழுத்துக்களையும் பிழையின்றிப் படித்து எழுதலாம்.",
    ),
    (
        "தமிழில் ஒரு நல்ல பத்தியை எவ்வாறு உருவாக்குவது?",
        "முதலில் மையக் கருத்தைத் தெளிவாக அறிமுகப்படுத்தி, காரண காரிய இணைப்புச் சொற்களால் தொடர்ந்துவரும் வாக்கியங்களைப் பொருத்தி, நிறைவான முடிவுரையுடன் முடிக்க வேண்டும்.",
    ),
    (
        "Vanakkam machi! Starv Silver-4 epdi help pannum?",
        "Vanakkam! Naan Starv Silver-4. Ungalukku English, Tamil, Tanglish conversation, Python/Java/SQL coding, apparam Google ecosystem concepts ellathulayum clear-aa step-by-step explain panna mudiyum.",
    ),
    (
        "Oru user question kekkum pothu AI epdi correct intent purinjikanum?",
        "Modhalla user greeting kekurangala, definition kekurangala, code kekurangala, illa web research venuma nu intent pirichu, verified knowledge illana internet sources check panni honest answer kudukkanum.",
    ),
    (
        "Write a clean Python function to deduplicate preserving order.",
        "def dedupe_preserve_order(items):\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]",
    ),
    (
        "Compare Java, C++, Python, JavaScript, SQL, and Bash concisely.",
        "Python drives rapid scripting and AI, Java runs portable JVM services, C++ handles low-level performance with RAII, JavaScript powers interactive browsers, SQL queries relational data, and Bash automates Linux pipelines.",
    ),
]

SILVER4_HELDOUT_PAIRS = [
    ("Hello Starv Silver-4, introduce yourself briefly.", "Hello! I am Starv Silver-4 (v4.2) running 500,000 word IDs across English, Tamil, Tanglish, coding, and general knowledge."),
    ("தமிழில் செயற்கை நுண்ணறிவு எவ்வாறு உதவுகிறது?", "செயற்கை நுண்ணறிவு கல்வி, மொழிபெயர்ப்பு, நிரலாக்கம் மற்றும் அன்றாடத் தகவல்களைத் தமிழில் எளிமையாகப் புரிந்துகொள்ள உதவுகிறது."),
    ("Tanglish-la BigQuery apparam Cloud Pub/Sub yen serthu use panranga?", "Pub/Sub live event messages-ai drop aagama stream pannum; BigQuery adha scalable analytics tables-la fast-aa SQL query panna udhavum."),
    ("How do Chrome V8 and WebGPU work together in modern web apps?", "V8 runs optimized JavaScript application logic while WebGPU dispatches parallel GPU compute shaders inside the browser."),
    ("Why is connecting words into coherent sentences essential for an assistant?", "Clear syntax connects facts, reasoning steps, and examples smoothly so users receive direct answers instead of isolated keywords."),
    ("How does Firestore enforce user-level security rules?", "Firestore evaluates declarative request.auth rules per document read or write before returning any query results."),
    ("What happens when a question exceeds verified local knowledge?", "StarV checks whether web research is allowed, gathers cited internet evidence, stores verified summaries, and admits any remaining uncertainty honestly."),
    ("Explain unit testing simply.", "Unit testing checks individual functions in isolation with repeatable inputs and assertions so regressions are caught early."),
]


def _atomic_torch_save(payload, target_path: Path, retries: int = 8) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def build_silver4_conv_datasets():
    heldout_records = []
    heldout_norms = set()
    for p, a in SILVER4_HELDOUT_PAIRS:
        heldout_norms.add(normalize_prompt(p))
        heldout_records.append({"prompt": p, "answer": a, "source": "silver4_heldout"})

    train_records = []
    seen_train = set()

    def _add(p, a, src, repeat=1):
        norm = normalize_prompt(p)
        if not norm or norm in heldout_norms or norm in seen_train:
            return
        seen_train.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": p, "answer": a, "source": src})

    for p, a in SILVER4_MULTIDOMAIN_QA_PAIRS:
        _add(p, a, "silver4_multidomain_qa", repeat=8)

    for p, a in SILVER3_MULTIDOMAIN_QA_PAIRS:
        _add(p, a, "silver3_multidomain_qa", repeat=4)

    for p, a in SILVER2_GOOGLE_QA_PAIRS:
        _add(p, a, "silver2_google_qa", repeat=3)

    for p, a in SILVER_EXTRA_TRAIN_PAIRS + NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add(p, a, "core_conversation", repeat=2)

    SILVER4_CONV_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER4_CONV_TRAIN_PATH.open("w", encoding="utf-8") as f_tr:
        for r in train_records:
            f_tr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with SILVER4_HELDOUT_PATH.open("w", encoding="utf-8") as f_ho:
        for r in heldout_records:
            f_ho.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_records, heldout_records


def _evaluate_sft_chunked(
    model: StarVSilver4LLM,
    samples: list[list[int]],
    pad_id: int,
    *,
    batch_size: int = 8,
    chunk_tokens: int = 64,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in iter_length_bucketed_batches(samples, batch_size, pad_id, random.Random(0)):
            loss_t, valid = model.chunked_cross_entropy_loss(
                x, y, ignore_index=-100, chunk_tokens=chunk_tokens
            )
            if valid > 0:
                total_loss += float(loss_t.item()) * valid
                total_tokens += valid
    avg = total_loss / max(1, total_tokens)
    return avg, math.exp(min(avg, 20.0))


def main():
    args = sys.argv[1:]
    resume_polish = "--resume" in args and SILVER4_FINAL_PATH.is_file()
    custom_epochs = None
    if "--epochs" in args:
        idx = args.index("--epochs")
        if idx + 1 < len(args):
            custom_epochs = max(1, int(args[idx + 1]))

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(2030)
    rng = random.Random(2030)

    tokenizer = StarVWordIDTokenizer.load(SILVER4_TOKENIZER_PATH)
    src_ckpt_path = SILVER4_FINAL_PATH if resume_polish else (
        SILVER4_PRETRAINED_PATH if SILVER4_PRETRAINED_PATH.is_file() else SILVER4_FINAL_PATH
    )
    ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=True)
    config = StarVSilver4Config(**dict(ckpt["config"]))
    model = StarVSilver4LLM(config)
    model.load_state_dict(ckpt["model_state"])

    train_records, heldout_records = build_silver4_conv_datasets()
    train_norm = {normalize_prompt(r["prompt"]) for r in train_records}
    heldout_norm = {normalize_prompt(r["prompt"]) for r in heldout_records}
    overlap = train_norm & heldout_norm
    if overlap:
        raise RuntimeError(f"Detected held-out prompt leakage: {overlap}")

    unk_id = tokenizer.vocab["<UNK>"]
    total_tok = 0
    unk_tok = 0
    for rec in train_records + heldout_records:
        for tid in tokenizer.encode(f"{rec['prompt']} {rec['answer']}", add_bos=False, add_eos=False):
            total_tok += 1
            if tid == unk_id:
                unk_tok += 1

    train_samples = encode_sft_pairs(tokenizer, train_records, config.context_length)
    heldout_samples = encode_sft_pairs(tokenizer, heldout_records, config.context_length)
    pad_id = tokenizer.vocab["<PAD>"]

    batch_size = 8
    grad_accum = 2
    chunk_tokens = 64
    init_ho_loss, init_ho_ppl = _evaluate_sft_chunked(
        model, heldout_samples, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
    )
    print(
        f"Starv Silver-4 (V4.2) Fine-tuning (resume={resume_polish}) | train_samples={len(train_samples)} | heldout_samples={len(heldout_samples)} "
        f"| prompt_overlap=0 | conv_unk={unk_tok}/{total_tok} | start_heldout_loss={init_ho_loss:.4f} (ppl={init_ho_ppl:.2f})",
        flush=True,
    )

    epochs = custom_epochs if custom_epochs is not None else 4
    lr = 1.6e-3 if resume_polish else 2.0e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015)
    batches_per_epoch = max(1, math.ceil(len(train_samples) / batch_size))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(8, int(0.08 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.20, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_tr_loss = float("inf")
    best_ho_loss = float("inf")
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        run_loss = 0.0
        run_tokens = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (x, y) in enumerate(iter_length_bucketed_batches(train_samples, batch_size, pad_id, rng), 1):
            loss_t, valid = model.chunked_cross_entropy_loss(
                x, y, ignore_index=-100, chunk_tokens=chunk_tokens
            )
            if valid <= 0:
                continue
            (loss_t / float(grad_accum)).backward()
            run_loss += float(loss_t.item()) * valid
            run_tokens += valid

            if (b_idx % grad_accum == 0) or (b_idx == batches_per_epoch):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        tr_loss = run_loss / max(1, run_tokens)
        ho_loss, ho_ppl = _evaluate_sft_chunked(
            model, heldout_samples, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
        )
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_ppl": round(math.exp(min(tr_loss, 20.0)), 2),
                "heldout_loss": round(ho_loss, 4),
                "heldout_ppl": round(ho_ppl, 2),
                "seconds": round(ep_sec, 1),
            }
        )
        print(
            f"  Epoch {epoch}/{epochs} ({ep_sec:.1f}s) | train_loss={tr_loss:.4f} | "
            f"heldout_loss={ho_loss:.4f} (ppl={ho_ppl:.2f})",
            flush=True,
        )

        if tr_loss < best_tr_loss:
            best_tr_loss = tr_loss
            best_ho_loss = min(best_ho_loss, ho_loss)
            _atomic_torch_save(
                {
                    "version": "v4.2",
                    "version_name": "Starv Silver-4",
                    "stage": "posttrained_500k_multilingual_qa",
                    "vocab_size": config.vocab_size,
                    "config": config.to_dict(),
                    "model_state": model.state_dict(),
                },
                SILVER4_FINAL_PATH,
            )

    total_sec = time.perf_counter() - t0
    report = {
        "version": "v4.2",
        "version_name": "Starv Silver-4",
        "stage": "posttrain_multilingual_qa",
        "model_path": str(SILVER4_FINAL_PATH.relative_to(PROJECT_ROOT)),
        "pretrained_path": str(SILVER4_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER4_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "train_samples": len(train_samples),
        "heldout_samples": len(heldout_records),
        "prompt_overlap": 0,
        "conv_unk_tokens": f"{unk_tok}/{total_tok}",
        "pretrained_heldout_loss": round(init_ho_loss, 4),
        "pretrained_heldout_ppl": round(init_ho_ppl, 2),
        "best_heldout_loss": round(best_ho_loss, 4),
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    SILVER4_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Starv Silver-4 final checkpoint -> {SILVER4_FINAL_PATH} (best_heldout_loss={best_ho_loss:.4f}) in {total_sec:.1f}s")


if __name__ == "__main__":
    main()
