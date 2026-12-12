import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_silver_v4 import StarVSilver2Config, StarVSilver2LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.posttrain_starv_brain import (
    NATURAL_CONVERSATION_TRAIN_PAIRS,
    encode_sft_pairs,
    evaluate_sft_loss,
    normalize_prompt,
)
from learning.training.posttrain_starv_silver import SILVER_EXTRA_TRAIN_PAIRS
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

SILVER2_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_tokenizer.json"
SILVER2_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_pretrained.pt"
SILVER2_FINAL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4.pt"
SILVER2_CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_conv_train.jsonl"
SILVER2_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_heldout.jsonl"
SILVER2_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_report.json"

# Version 4 ('Starv Silver-2') Google concepts, paragraph creation, and QA pairs.
SILVER2_GOOGLE_QA_PAIRS = [
    ("Which model version are you?", "I am Starv Silver-2, Version 4 of StarV, trained with 150,000 word IDs across Google concepts, connected sentences, and natural conversation."),
    ("What makes Starv Silver-2 special?", "Starv Silver-2 uses 150,000 word IDs trained on multi-domain Google concepts, sentence and paragraph connection, and user question answering."),
    ("Compare Cloud Firestore and Firebase Realtime Database.", "Cloud Firestore organizes structured documents in collections for richer queries, whereas Realtime Database uses one JSON tree tuned for very low-latency live sync."),
    ("How does Firebase Authentication work with security rules?", "Firebase Authentication verifies users via passwords, federated login, or custom JWTs and passes their UID cleanly into Cloud Firestore or database security rules."),
    ("What do Cloud Functions for Firebase do?", "Cloud Functions run serverless backend JavaScript, TypeScript, or Python code automatically on Auth events, database writes, or HTTPS requests."),
    ("What are Chrome Core Web Vitals?", "Core Web Vitals measure real web experience through Largest Contentful Paint for loading, Interaction to Next Paint for responsiveness, and Cumulative Layout Shift for visual stability."),
    ("How are Manifest V3 Chrome extensions structured?", "Manifest V3 moves persistent background logic into event-driven Service Workers, forbids remote code, and connects DevTools pages cleanly through message passing."),
    ("Explain TensorFlow, Keras, SavedModel, and TFLite simply.", "TensorFlow executes numerical graphs across CPUs or TPUs, Keras provides the model-building API, SavedModel packages portable checkpoints, and TFLite optimizes them for mobile devices."),
    ("What is TensorBoard used for?", "TensorBoard visualizes training loss curves, neural execution graphs, weight histograms, and embedding spaces during machine learning experiments."),
    ("How does Google Search discover and index web pages?", "Googlebot scans links and XML sitemaps obeying robots.txt, renders content, selects canonical URLs, and stores pages in the search index."),
    ("Why add JSON-LD structured data for Search?", "Structured data explicitly labels recipes, events, products, or FAQs so Google Search can understand content and display rich snippets."),
    ("Explain Flutter StatelessWidget vs StatefulWidget.", "StatelessWidget draws immutable UI from parent arguments, while StatefulWidget holds mutable State data that triggers UI rebuilds through setState."),
    ("What is BuildContext in Flutter?", "BuildContext locates where a widget sits inside the widget tree so it can read ancestors like Theme, MediaQuery, Navigator, or InheritedWidget providers."),
    ("How does Google Safe Browsing protect users?", "Safe Browsing checks sites, downloads, and extensions in real time across Chrome, Search, Gmail, and Play Protect to block phishing and harmful software."),
    ("How does Incognito mode protect privacy on shared devices?", "Incognito prevents Chrome from saving local browsing history, cookies, and site data on the device after you close all Incognito windows."),
    ("What is the difference between GKE Autopilot and Standard mode?", "GKE Autopilot lets Google manage nodes and scaling automatically per Pod, while Standard mode gives teams direct control over cluster VM nodes."),
    ("How does BigQuery keep petabyte SQL queries fast?", "BigQuery runs serverless SQL over partitioned and clustered tables using scalable compute slots that scan only the needed data segments."),
    ("Explain Google Pub/Sub in one sentence.", "Pub/Sub decouples distributed services by letting publishers send event messages to topics that subscribers receive through push webhooks or pull requests."),
    ("How did PageRank, MapReduce, and TPUs lead to AlphaFold and Gemma?", "PageRank and MapReduce scaled web graphs and cluster processing, custom TPUs accelerated tensor math, and DeepMind built AlphaFold for protein structure and Gemma open models."),
    ("Connect Firestore, Authentication, and Cloud Functions into one paragraph.", "Modern serverless apps verify users with Firebase Authentication before storing structured records in Cloud Firestore. Whenever new documents arrive, Cloud Functions react automatically to validate inputs, update summaries, or trigger notifications safely."),
    ("Connect Core Web Vitals, Search Console, and caching into one clear paragraph.", "Strong site performance improves both user comfort and Search experience by keeping LCP fast, INP responsive, and CLS stable. Using Cache-Control headers alongside Search Console and CrUX reports lets developers catch slow pages early."),
    (
        "[Previous context] User: Compare Cloud Firestore and Realtime Database. AI: Firestore uses queried document collections while Realtime Database uses one fast JSON tree. [End context] User question: Which fits complex multi-field filters better?",
        "Cloud Firestore fits complex multi-field queries better because its collection-and-document model supports indexed filtering and scalable sorting.",
    ),
    (
        "[Previous context] User: Explain Core Web Vitals. AI: LCP checks loading, INP checks interactivity, and CLS checks layout stability. [End context] User question: What target keeps CLS healthy?",
        "Google recommends keeping Cumulative Layout Shift under 0.1 so visible page elements stay stable while assets load.",
    ),
]

# Strictly disjoint held-out prompts (0 prompt overlap with training).
SILVER2_HELDOUT_PAIRS = [
    ("Hi, can you help me out today?", "Hi! Of course, let me know what you would like to work on today."),
    ("Thanks a lot for explaining everything clearly.", "You're very welcome! I'm always glad to help break things down simply."),
    ("How does TFLite differ from SavedModel?", "SavedModel stores full portable TensorFlow graphs for servers, while TFLite converts and quantizes models into compact FlatBuffer files for mobile devices."),
    ("Why do Manifest V3 extensions replace background pages?", "Manifest V3 uses short-lived event-driven Service Workers and strict local bundling to lower memory use and block remote-code risks."),
    ("When should I use BuildContext in Flutter?", "Use BuildContext inside build methods to look up ancestor widgets such as Theme, MediaQuery, Navigator, or shared InheritedWidget state."),
    ("What are Cloud Storage storage classes used for?", "Standard, Nearline, Coldline, and Archive tiers match data access frequency with lower storage costs over time."),
    ("What problem did DeepMind AlphaFold solve?", "AlphaFold predicts accurate 3D protein structures directly from amino-acid sequences using neural architectures like Evoformer."),
    ("Connect encryption, backups, and reliability into one clear sentence.", "Regular backups paired with strong encryption protect sensitive records while keeping recovery systems ready for reliability."),
    ("Explain why ETag conditional requests are helpful.", "Conditional requests let the server send 304 Not Modified when content is unchanged, saving bandwidth and loading pages faster."),
    ("How do passkeys protect against phishing websites?", "Passkeys verify the genuine site domain cryptographically with local biometrics or a PIN, so spoofed pages fail."),
    (
        "[Previous context] User: Passkeys use local biometrics locked to real site domains. [End context] User question: Why is that better than a reused password?",
        "Because even if someone builds a fake login page, a passkey will not authenticate on the wrong domain.",
    ),
    (
        "[Previous context] User: Self-supervised pre-training learns grammar and knowledge from prose. [End context] User question: What step turns that into a chatbot?",
        "Supervised conversation post-training aligns the pre-trained model to answer user prompts directly and helpfully.",
    ),
]


def build_silver2_conv_datasets():
    heldout_records = []
    heldout_norms = set()
    for p, a in SILVER2_HELDOUT_PAIRS:
        heldout_norms.add(normalize_prompt(p))
        heldout_records.append({"prompt": p, "answer": a, "source": "silver2_heldout"})

    train_records = []
    seen_train = set()

    def _add(p, a, src, repeat=1):
        norm = normalize_prompt(p)
        if not norm or norm in heldout_norms:
            return
        if norm in seen_train:
            return
        seen_train.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": p, "answer": a, "source": src})

    for p, a in SILVER2_GOOGLE_QA_PAIRS:
        _add(p, a, "silver2_google_qa", repeat=6)

    for p, a in SILVER_EXTRA_TRAIN_PAIRS:
        _add(p, a, "silver_core", repeat=4)

    for p, a in NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add(p, a, "natural_conv_core", repeat=4)

    # Clean non-templated V1/V2 cross-domain Q&As
    v2_corpus = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_corpus.jsonl"
    if v2_corpus.exists():
        extras = []
        with v2_corpus.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source") not in ("v1_base_corpus", "v2_review_cards"):
                    continue
                prompt = str(rec.get("prompt", "")).strip()
                answer = str(rec.get("answer", "")).strip()
                if not prompt or not answer or len(answer.split()) > 42:
                    continue
                if any(
                    prefix in answer
                    for prefix in ("In brief,", "Simply put,", "In simple terms,", "Think of ")
                ):
                    continue
                extras.append((prompt, answer, f"v2:{rec.get('domain', 'general')}"))
        rng_extra = random.Random(42)
        rng_extra.shuffle(extras)
        for p, a, src in extras[:80]:
            _add(p, a, src, repeat=1)

    SILVER2_CONV_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER2_CONV_TRAIN_PATH.open("w", encoding="utf-8") as f_tr:
        for r in train_records:
            f_tr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with SILVER2_HELDOUT_PATH.open("w", encoding="utf-8") as f_ho:
        for r in heldout_records:
            f_ho.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_records, heldout_records


def main():
    args = sys.argv[1:]
    resume_polish = "--resume" in args
    custom_epochs = None
    if "--epochs" in args:
        idx = args.index("--epochs")
        if idx + 1 < len(args):
            custom_epochs = int(args[idx + 1])
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(2027)
    rng = random.Random(2027)

    tokenizer = StarVWordIDTokenizer.load(SILVER2_TOKENIZER_PATH)
    src_ckpt_path = SILVER2_FINAL_PATH if (resume_polish and SILVER2_FINAL_PATH.exists()) else SILVER2_PRETRAINED_PATH
    ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=True)
    config = StarVSilver2Config(**dict(ckpt["config"]))
    model = StarVSilver2LLM(config)
    model.load_state_dict(ckpt["model_state"])

    train_records, heldout_records = build_silver2_conv_datasets()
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

    prior_report = {}
    if resume_polish and SILVER2_REPORT_PATH.exists():
        prior_report = json.loads(SILVER2_REPORT_PATH.read_text(encoding="utf-8"))

    init_ho_loss, init_ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
    pretrained_ho_loss = float(prior_report.get("pretrained_heldout_loss", init_ho_loss))
    pretrained_ho_ppl = float(prior_report.get("pretrained_heldout_ppl", init_ho_ppl))
    print(
        f"Starv Silver-2 (V4) Post-training (resume={resume_polish}) | train_samples={len(train_samples)} | heldout_samples={len(heldout_samples)} "
        f"| prompt_overlap=0 | conv_unk={unk_tok}/{total_tok} | start_heldout_loss={init_ho_loss:.4f} (ppl={init_ho_ppl:.2f})"
    )

    epochs = custom_epochs if custom_epochs is not None else (8 if resume_polish else 18)
    batch_size = 24
    lr = 1.6e-3 if resume_polish else 3.0e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015)
    steps_per_epoch = max(1, math.ceil(len(train_samples) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(8, int(0.06 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.20, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)

    history = list(prior_report.get("history", [])) if resume_polish else []
    start_epoch = len(history)
    best_ho_loss = min([float(prior_report.get("best_heldout_loss", float("inf")))] + [init_ho_loss])
    best_ho_epoch = int(ckpt.get("posttrain_metrics", {}).get("best_heldout_epoch", start_epoch))
    best_score = float("inf")
    t_start = time.perf_counter()

    for rel_epoch in range(1, epochs + 1):
        epoch = start_epoch + rel_epoch
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_tokens = 0

        for x, y in iter_length_bucketed_batches(train_samples, batch_size, pad_id, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits.view(-1, config.vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            valid = int((y != -100).sum().item())
            running_loss += float(loss.item()) * valid
            running_tokens += valid

        train_loss = running_loss / max(1, running_tokens)
        train_ppl = math.exp(min(20.0, train_loss))
        ho_loss, ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_ppl": round(train_ppl, 2),
                "heldout_loss": round(ho_loss, 4),
                "heldout_ppl": round(ho_ppl, 2),
                "seconds": round(ep_sec, 1),
            }
        )
        print(
            f"Epoch {epoch:02d}/{start_epoch + epochs} | train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) "
            f"| heldout_loss={ho_loss:.4f} (ppl={ho_ppl:.2f}) | {ep_sec:.1f}s"
        )

        if ho_loss < best_ho_loss:
            best_ho_loss = ho_loss
            best_ho_epoch = epoch

        score = 0.35 * ho_loss + 0.65 * train_loss
        if (resume_polish or epoch >= 10) and score < best_score:
            best_score = score
            tmp_path = SILVER2_FINAL_PATH.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "version": "v4",
                    "version_name": "Starv Silver-2",
                    "stage": "posttrain_google_concepts_qa",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_silver_v4_tokenizer.json",
                    "pretrained_from": "ai_core/starv_silver_v4_pretrained.pt",
                    "posttrain_metrics": {
                        "selected_epoch": epoch,
                        "best_heldout_epoch": best_ho_epoch,
                        "pretrained_heldout_loss": round(pretrained_ho_loss, 4),
                        "best_heldout_loss": round(best_ho_loss, 4),
                        "selected_heldout_loss": round(ho_loss, 4),
                        "selected_heldout_ppl": round(ho_ppl, 2),
                        "final_train_loss": round(train_loss, 4),
                    },
                },
                tmp_path,
            )
            for attempt in range(5):
                try:
                    os.replace(tmp_path, SILVER2_FINAL_PATH)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.5)

    best_ckpt = torch.load(SILVER2_FINAL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    probe_prompts = [
        "Hello!",
        "Which model version are you?",
        "What are Chrome Core Web Vitals?",
        "Compare Cloud Firestore and Firebase Realtime Database.",
        "Connect Firestore, Authentication, and Cloud Functions into one paragraph.",
        "Hi, can you help me out today?",  # held-out
        "What problem did DeepMind AlphaFold solve?",  # held-out
        "How does TFLite differ from SavedModel?",  # held-out
    ]
    sample_outputs = []
    for p in probe_prompts:
        out = model.generate_text(tokenizer, p, max_new_tokens=60, temperature=0.0, repetition_penalty=1.22)
        sample_outputs.append({"prompt": p, "response": out})
        print(f"[Sample] Q: {p!r}\n         A: {out!r}")

    total_sec = time.perf_counter() - t_start
    report = {
        "version": "v4",
        "version_name": "Starv Silver-2",
        "stage": "posttrain_google_concepts_qa",
        "model_path": str(SILVER2_FINAL_PATH.relative_to(PROJECT_ROOT)),
        "pretrained_path": str(SILVER2_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER2_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "train_samples": len(train_samples),
        "heldout_samples": len(heldout_samples),
        "prompt_overlap": len(overlap),
        "conv_unk_tokens": f"{unk_tok}/{total_tok}",
        "pretrained_heldout_loss": round(pretrained_ho_loss, 4),
        "pretrained_heldout_ppl": round(pretrained_ho_ppl, 2),
        "best_heldout_loss": round(best_ho_loss, 4),
        "total_seconds": round(total_sec, 1),
        "history": history,
        "sample_outputs": sample_outputs,
    }
    SILVER2_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Starv Silver-2 post-training completed in {total_sec:.1f}s -> saved {SILVER2_FINAL_PATH}")


if __name__ == "__main__":
    main()
