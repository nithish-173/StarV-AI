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

from ai_core.starv_silver_v4_1 import StarVSilver3Config, StarVSilver3LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.posttrain_starv_brain import (
    NATURAL_CONVERSATION_TRAIN_PAIRS,
    encode_sft_pairs,
    evaluate_sft_loss,
    normalize_prompt,
)
from learning.training.posttrain_starv_silver import SILVER_EXTRA_TRAIN_PAIRS
from learning.training.posttrain_starv_silver2 import SILVER2_GOOGLE_QA_PAIRS
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

SILVER3_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_tokenizer.json"
SILVER3_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_pretrained.pt"
SILVER3_FINAL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1.pt"
SILVER3_CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_conv_train.jsonl"
SILVER3_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_heldout.jsonl"
SILVER3_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_1_report.json"

# Version 4.1 ('Starv Silver-3', 250,000 Word IDs / 2.5 Lakhs) Training Q&A Pairs
SILVER3_MULTIDOMAIN_QA_PAIRS = [
    # Identity & Version 4.1 Capabilities
    (
        "Which model version are you?",
        "I am Starv Silver-3, Version 4.1 of StarV, trained with 250,000 word IDs (2.5 Lakhs) across English, Tamil, Tanglish, Programming Languages, Google ecosystem concepts, and General Knowledge.",
    ),
    (
        "Tell me about Starv Silver-3.",
        "Starv Silver-3 is StarV Version 4.1 running a 250,000 word-ID vocabulary that learns how words connect into clear sentences and paragraphs for natural conversation and accurate question answering.",
    ),
    (
        "What languages and domains can Starv Silver-3 understand?",
        "Starv Silver-3 understands English, Tamil, Tanglish, Programming Languages such as Python, C, C++, Java, JavaScript, HTML, CSS, SQL, and Shell, plus Google Cloud concepts and General Knowledge.",
    ),
    # Tamil Natural Conversation, Science, Programming & Sentence Connection
    (
        "வணக்கம்! நீங்கள் யார்?",
        "வணக்கம்! நான் Starv Silver-3 (பதிப்பு 4.1). ஆங்கிலம், தமிழ், தங்க்ளிஷ், நிரலாக்க மொழிகள் மற்றும் பொது அறிவு ஆகியவற்றில் உங்களுக்கு உதவத் தயாராக இருக்கிறேன்.",
    ),
    (
        "நலமா? இன்று எனக்கு எப்படி உதவ முடியும்?",
        "நான் நன்றாக இருக்கிறேன், நன்றி! தமிழ், ஆங்கிலம், கணினி அறிவியல் மற்றும் நிரலாக்கம் தொடர்பான உங்கள் கேள்விகளுக்குத் தெளிவான பதில்கள் தர முடியும்.",
    ),
    (
        "பைதான் மொழி எதற்காகப் பயன்படுகிறது?",
        "பைதான் இணையச் செயலிகள், தரவு அறிவியல், செயற்கை நுண்ணறிவு மற்றும் தானியங்கு நிரல்கள் உருவாக்க எளிமையாகவும் விரைவாகவும் பயன்படுகிறது.",
    ),
    (
        "கணினி நினைவகம் மற்றும் சேமிப்பகம் எவ்வாறு வேறுபடுகின்றன?",
        "நினைவகம் தற்போது இயங்கும் நிரல்களுக்கான தற்காலிகத் தரவை வேகமாக வைத்திருக்கும்; சேமிப்பகம் மின்சாரம் இல்லாதபோதும் கோப்புகளை நீண்ட காலம் பாதுகாக்கும்.",
    ),
    (
        "சொற்களை இணைத்து நல்ல தமிழ் வாக்கியம் எழுதுவது எப்படி?",
        "சரியான எழுவாய், செயப்படுபொருள் மற்றும் பயனிலையைத் தெளிவான இணைப்புச் சொற்களுடன் பொருத்தினால் பொருள் முழுமையான தமிழ் வாக்கியம் உருவாகும்.",
    ),
    (
        "தமிழ், கணினி மற்றும் கல்வி ஆகியவற்றை இணைத்து ஒரு பத்தி எழுதுங்கள்.",
        "நவீன கணினி மற்றும் இணையத் தொழில்நுட்பம் தமிழ் மொழியில் கல்வி கற்பதை எளிதாக்கியுள்ளது. மாணவர்கள் தங்கள் தாய்மொழியிலேயே அறிவியல் மற்றும் நிரலாக்கக் கருத்துகளைத் தெளிவாகப் புரிந்துகொள்ள முடிகிறது.",
    ),
    (
        "சூரிய ஒளி ஆற்றலின் நன்மை என்ன?",
        "சூரிய ஒளி ஆற்றல் புதுப்பிக்கத்தக்கது, சுற்றுச்சூழல் மாசுபாட்டைக் குறைக்கும், மற்றும் நீண்ட காலத்திற்குத் தூய்மையான மின்சாரம் வழங்கும்.",
    ),
    # Tanglish Natural Conversation, Coding, & Google Ecosystem Q&A
    (
        "Vanakkam! Epdi irukinga?",
        "Vanakkam! Naan nalla irukken, nandri. Innikku ungalukku English, Tamil, Tanglish, coding illa general knowledge-la enna help venum?",
    ),
    (
        "Python-la function eppadi clear-aa ezhuthalam?",
        "Python-la def keyword use panni chinna single-purpose function ezhudhungga; clear parameter names, docstring, apparam return value kudutha code romba readable-aa irukkum.",
    ),
    (
        "RAM-kum SSD-kum enna difference?",
        "RAM temporarily running programs-oda data-va romba fast-aa vachukkum, aana power off aana data pogum; SSD permanent storage-aa files-ai save panni vaikkum.",
    ),
    (
        "SQL database-la index yen use panranga?",
        "SQL tables-la rows adhigama irukkum pothu full table scan pannama query rows-ai romba fast-aa search panni edukka index use panranga.",
    ),
    (
        "Google Cloud Run and BigQuery eppadi work aaguthu?",
        "Cloud Run stateless containers-ai traffic-ku etha maathiri automatic scale pannum; BigQuery petabyte tables-la partitioned serverless SQL queries-ai vegamaa run pannum.",
    ),
    (
        "Android app build panna Kotlin yen best choice-aa irukku?",
        "Kotlin null safety, clean coroutines for async tasks, apparam Jetpack Compose UI-oda seamless-aa work aagurathala Android app development fast-aagavum safe-aagavum irukkum.",
    ),
    (
        "Sentence and paragraph words-ai eppadi correct-aa connect pannalam?",
        "Modhalla clear subject and verb choose panni short sentence create pannunga, apparam because, because of, meanwhile, athanaala maathiri connectors use panni coherent paragraph build pannalam.",
    ),
    # Google Extended Concepts (Gemini, Workspace, Android, Maps, Cloud Run, Spanner)
    (
        "What is Gemini and how does Vertex AI support it?",
        "Gemini is Google DeepMind's multimodal model family for text, code, images, audio, and video, while Vertex AI provides tuning, embeddings search, and managed deployment workflows.",
    ),
    (
        "How do Google Workspace APIs keep documents and mail secure?",
        "Google Workspace uses OAuth scoped permissions, Drive viewer and editor ACLs, and Gmail SPF, DKIM, and DMARC cryptographic checks to protect accounts and files.",
    ),
    (
        "Compare Cloud Spanner and Cloud SQL simply.",
        "Cloud SQL runs managed PostgreSQL or MySQL instances for regional workloads, whereas Cloud Spanner provides globally distributed relational SQL with strong TrueTime consistency.",
    ),
    (
        "What role do Kotlin coroutines play in Jetpack Compose Android apps?",
        "Kotlin coroutines run network and database operations off the main UI thread cleanly so Jetpack Compose interfaces stay smooth and responsive without blocking frames.",
    ),
    # Programming Languages Q&A
    (
        "Compare C, C++, Python, and Java briefly.",
        "C gives direct manual memory control, C++ adds RAII and zero-cost templates, Java runs portable JVM bytecode with strong threading, and Python offers rapid readable development.",
    ),
    (
        "How do HTML, CSS, JavaScript, and SQL work together in web apps?",
        "HTML builds page structure, CSS styles layout and colors, JavaScript handles browser interactivity and API calls, and SQL manages persistent relational data on the server.",
    ),
    (
        "What is the difference between Bash and PowerShell?",
        "Bash streams text pipelines across Linux tools cleanly, while PowerShell passes structured .NET objects across cmdlets on Windows and cross-platform shells.",
    ),
    (
        "How do you connect Python, SQLite, and FastAPI in one backend paragraph?",
        "A clean FastAPI backend validates incoming JSON payloads with Pydantic before calling parameterized sqlite3 queries. By committing transactions inside context managers and separating route handlers cleanly, Python services stay reliable and easy to test.",
    ),
    # General Knowledge & Reasoning Q&A
    (
        "How does photosynthesis work in plants?",
        "During photosynthesis, plant chloroplasts absorb sunlight with chlorophyll to convert carbon dioxide and water into glucose energy while releasing oxygen gas.",
    ),
    (
        "What causes day and night on Earth?",
        "Earth rotates steadily on its tilted axis once every 24 hours, so the side facing the Sun experiences daylight while the opposite side has night.",
    ),
    (
        "Explain supply and demand in simple economics.",
        "When buyers want more of a good than sellers currently offer, prices tend to rise until higher production or lower demand restores balance.",
    ),
    (
        "How should an assistant handle a question when verified facts are missing?",
        "Instead of guessing facts, an assistant should state clearly what is verified, point out any missing information honestly, and avoid fabricating details.",
    ),
    # Multi-Turn Contextual Follow-ups
    (
        "[Previous context] User: Explain Cloud Spanner briefly. AI: Cloud Spanner delivers globally distributed SQL with TrueTime consistency. [End context] User question: When should a team pick it over single-region SQL?",
        "Teams pick Cloud Spanner when an application needs horizontal global writes and strong relational consistency across multiple continents.",
    ),
    (
        "[Previous context] User: Tamil-la coding padikka mudiyuma? AI: Aamam, basic programming concepts-ai Tamil-la clear-aa purinjikkalam. [End context] User question: First endha language start pannalam?",
        "Beginner-ku Python start pannurathu romba nalla irukkum, yenna syntax simple-aa irukkum and logics easy-aa purinjikkalam.",
    ),
    # Core Identity, Java & Knowledge Clarification Q&A
    (
        "What is your name?",
        "My name is StarV AI, running on Starv Silver-3 (Version 4.1, 250,000 word IDs). I help with English, Tamil, Tanglish, programming, and verified web research.",
    ),
    (
        "What is Java?",
        "Java is a strongly typed, class-based, object-oriented programming language compiled to portable bytecode that runs on the Java Virtual Machine (JVM).",
    ),
    (
        "Create a Hello world Java program.",
        "public class Main { public static void main(String[] args) { System.out.println(\"Hello, World!\"); } }",
    ),
    (
        "What is knowledge?",
        "Knowledge is verified, organized understanding built from facts, concepts, and reasoning so questions can be answered accurately and reliably.",
    ),
    # Comprehensive Tamil Language Literacy: Alphabet, Reading, Writing, Understanding & Speaking
    (
        "How many letters are in the Tamil alphabet?",
        "The standard Tamil alphabet (தமிழ் எழுத்துக்கள்) has 247 letters: 12 Uyir vowels (உயிரெழுத்துக்கள் அ–ஔ), 18 Mei consonants (மெய்யெழுத்துக்கள் க்–ன்), 216 Uyirmei consonant-vowel combinations (உயிர்மெய்யெழுத்துக்கள்), and 1 Ayutha Ezhuthu (ஆய்த எழுத்து ஃ).",
    ),
    (
        "தமிழ் எழுத்துக்கள் எத்தனை வகைப்படும்?",
        "தமிழ் எழுத்துக்கள் மொத்தம் 247 ஆகும். அவை 12 உயிரெழுத்துக்கள் (அ முதல் ஔ வரை), 18 மெய்யெழுத்துக்கள் (க் முதல் ன் வரை), 216 உயிர்மெய்யெழுத்துக்கள் மற்றும் 1 ஆய்த எழுத்து (ஃ) ஆகும்.",
    ),
    (
        "Teach me the 12 Tamil Uyir vowel letters for reading and writing.",
        "The 12 Tamil Uyir vowels (உயிரெழுத்துக்கள்) are அ (a), ஆ (ā), இ (i), ஈ (ī), உ (u), ஊ (ū), எ (e), ஏ (ē), ஐ (ai), ஒ (o), ஓ (ō), ஔ (au). Five are short Kuril vowels (அ, இ, உ, எ, ஒ) and seven are long Nedil vowels (ஆ, ஈ, ஊ, ஏ, ஐ, ஓ, ஔ).",
    ),
    (
        "What are the 18 Tamil Mei consonants and their three sound groups?",
        "The 18 Tamil Mei consonants (மெய்யெழுத்துக்கள்) carry a pulli dot above the base letter and split into three groups of six: Vallinam hard consonants (க், ச், ட், த், ப், ற்), Mellinam nasal consonants (ங், ஞ், ண், ந், ம், ன்), and Idaiyinam medial consonants (ய், ர், ல், வ், ழ், ள்).",
    ),
    (
        "How do you write Tamil Uyirmei consonant-vowel combinations?",
        "Every Tamil Uyirmei syllable blends one of 18 Mei consonants with one of 12 Uyir vowels, forming 216 letters. Plain க carries 'a'; adding vowel signs produces கா (ā), கி (i), கீ (ī), கு (u), கூ (ū), கெ (e), கே (ē), கை (ai), கொ (o), கோ (ō), and கௌ (au).",
    ),
    (
        "How do you learn Tamil reading pronunciation accurately?",
        "To read Tamil clearly, count one beat for Kuril short vowels and two beats for Nedil long vowels, pronounce pure Mei consonants ending with the pulli dot (க், ம், ழ்) without adding a trailing vowel, and distinguish ண/ந/ன nasal tones plus ழ/ள/ல lateral sounds.",
    ),
    (
        "தமிழ் எழுதுவது மற்றும் படிப்பது எப்படி கற்றுக்கொள்வது?",
        "முதலில் அ முதல் ஔ வரை 12 உயிர் எழுத்துக்களையும், க் முதல் ன் வரை 18 மெய் எழுத்துக்களையும் எழுதிப் பழகுங்கள். பின்னர் புள்ளி நீக்கி உயிர்மெய் குறியீடுகளான ா, ி, ீ, ு, ூ, ெ, ே, ை, ொ, ோ, ௌ சேர்த்துச் சொற்களைப் படித்து எழுதலாம்.",
    ),
    (
        "How is normal Tamil grammar structured for understanding sentences?",
        "Tamil normally follows Subject-Object-Verb (SOV) order. For example, நான் தமிழ் படிக்கிறேன் means 'I study Tamil' (நான் = I, தமிழ் = Tamil, படிக்கிறேன் = am studying), where verb endings show person, number, gender, and tense.",
    ),
    (
        "Teach me everyday spoken Tamil conversation phrases.",
        "Useful everyday Tamil phrases: வணக்கம் (Vanakkam - Hello), எப்படி இருக்கீங்க? (Eppadi irukkeenga? - How are you?), நான் நல்லா இருக்கேன் (Naan nallaa irukken - I am fine), நன்றி (Nandri - Thank you), சாப்பிட்டீங்களா? (Saappitteengala? - Have you eaten?), நாளை பார்க்கலாம் (Naalai paarkkalaam - See you tomorrow).",
    ),
    (
        "வணக்கம், தமிழில் சாதாரணமாகப் பேசக் கற்றுக்கொடுங்கள்.",
        "தினசரி தமிழில் பேசும்போது எளிய சொற்றொடர்களைப் பயன்படுத்தலாம்: வணக்கம்! நலமா இருக்கீங்களா? நான் நன்றாக இருக்கிறேன், நன்றி. உங்கள் பெயர் என்ன? என்னால் புரியவில்லை, தயவுசெய்து மீண்டும் சொல்லுங்கள்.",
    ),
]

# Strictly disjoint held-out prompts (0 overlap with conv_train)
SILVER3_HELDOUT_PAIRS = [
    ("Hello Starv Silver-3, how are you?", "Hello! I am doing well and ready to assist you in English, Tamil, Tanglish, programming, or general knowledge."),
    ("நன்றி! தமிழில் ஒரு சின்ன அறிவியல் தகவல் சொல்லுங்கள்.", "மகிழ்ச்சி! தாவரங்கள் ஒளிச்சேர்க்கை மூலம் சூரிய ஒளியையும் கார்பன் டை ஆக்சைடையும் பயன்படுத்தி உணவும் ஆக்சிஜனும் தயாரிக்கின்றன."),
    ("Tanglish-la SQL JOIN yen use panrom?", "SQL JOIN use panni rendu separate tables-la irukkura related rows-ai common key moolam onna serthu read pannalam."),
    ("Why are Kotlin ViewModels helpful on Android?", "ViewModel preserves UI state across screen rotations and coordinates coroutines safely inside the Android lifecycle."),
    ("How does HTTPS TLS protect browser connections?", "TLS encrypts data between browser and server with authenticated certificates so attackers cannot read or alter traffic in transit."),
    ("Connect variables, loops, and functions into one clear sentence.", "Programming combines named variables for data, loops for repetition, and functions for reusable logic."),
    ("Explain Earth's water cycle briefly.", "Solar heat evaporates ocean water into vapor, clouds condense and fall as rain or snow, and rivers carry freshwater back to the sea."),
    ("Why should AI avoid guessing when knowledge is missing?", "Admitting gaps honestly prevents misinformation and builds trustworthy reasoning."),
    (
        "[Previous context] User: BigQuery handles serverless analytics. [End context] User question: What speeds up large BigQuery scans?",
        "Partitioning and clustering tables restrict BigQuery compute slots to scanning only relevant data blocks.",
    ),
    (
        "[Previous context] User: Python-la error handling epdi pannanum? [End context] User question: Athukku enna keyword use panrom?",
        "Python-la expected errors-ai handle panna try and except keywords use panni clean fallback behavior kodukkalam.",
    ),
]


def build_silver3_conv_datasets():
    heldout_records = []
    heldout_norms = set()
    for p, a in SILVER3_HELDOUT_PAIRS:
        heldout_norms.add(normalize_prompt(p))
        heldout_records.append({"prompt": p, "answer": a, "source": "silver3_heldout"})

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

    for p, a in SILVER3_MULTIDOMAIN_QA_PAIRS:
        _add(p, a, "silver3_multidomain_qa", repeat=12)

    for p, a in SILVER2_GOOGLE_QA_PAIRS:
        _add(p, a, "silver2_google_qa", repeat=5)

    for p, a in SILVER_EXTRA_TRAIN_PAIRS:
        _add(p, a, "silver_core", repeat=4)

    for p, a in NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add(p, a, "natural_conv_core", repeat=4)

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
                if any(prefix in answer for prefix in ("In brief,", "Simply put,", "In simple terms,", "Think of ")):
                    continue
                extras.append((prompt, answer, f"v2:{rec.get('domain', 'general')}"))
        rng_extra = random.Random(42)
        rng_extra.shuffle(extras)
        for p, a, src in extras[:90]:
            _add(p, a, src, repeat=1)

    SILVER3_CONV_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER3_CONV_TRAIN_PATH.open("w", encoding="utf-8") as f_tr:
        for r in train_records:
            f_tr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with SILVER3_HELDOUT_PATH.open("w", encoding="utf-8") as f_ho:
        for r in heldout_records:
            f_ho.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_records, heldout_records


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


def ensure_sft_vocab_coverage(tokenizer: StarVWordIDTokenizer) -> int:
    """Populate any unseen SFT or 247 Tamil alphabet tokens into unused upper slots (>=150000)."""
    uyir = ["அ", "ஆ", "இ", "ஈ", "உ", "ஊ", "எ", "ஏ", "ஐ", "ஒ", "ஓ", "ஔ"]
    mei_bases = ["க", "ங", "ச", "ஞ", "ட", "ண", "த", "ந", "ப", "ம", "ய", "ர", "ல", "வ", "ழ", "ள", "ற", "ன"]
    mei = [base + "\u0bcd" for base in mei_bases]
    vowel_signs = ["", "\u0bbe", "\u0bbf", "\u0bc0", "\u0bc1", "\u0bc2", "\u0bc6", "\u0bc7", "\u0bc8", "\u0bca", "\u0bcb", "\u0bcc"]
    uyirmei = [base + sign for base in mei_bases for sign in vowel_signs]
    tamil_alphabet_247 = uyir + mei + uyirmei + ["ஃ"]

    needed_tokens: list[str] = []
    seen_needed: set[str] = set()
    for token in tamil_alphabet_247:
        if token not in tokenizer.vocab and token not in seen_needed:
            needed_tokens.append(token)
            seen_needed.add(token)

    for p, a in SILVER3_MULTIDOMAIN_QA_PAIRS + SILVER3_HELDOUT_PAIRS:
        for tok in StarVWordIDTokenizer.split_words(f"{p} {a}"):
            if tok not in tokenizer.vocab and tok.lower() not in tokenizer.vocab and tok not in seen_needed:
                needed_tokens.append(tok)
                seen_needed.add(tok)

    if not needed_tokens:
        return 0

    used_ids = set(range(150000))
    for path in (
        PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_pretrain.jsonl",
        SILVER3_CONV_TRAIN_PATH,
        SILVER3_HELDOUT_PATH,
    ):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = " ".join(str(rec.get(k, "")) for k in ("text", "prompt", "answer"))
                used_ids.update(tokenizer.encode(txt, add_bos=False, add_eos=False))

    unused_slots = [idx for idx in range(len(tokenizer.vocab) - 1, 149999, -1) if idx not in used_ids]
    if len(needed_tokens) > len(unused_slots):
        raise RuntimeError(f"Insufficient unused slots ({len(unused_slots)}) for {len(needed_tokens)} new tokens.")

    for tok, slot in zip(needed_tokens, unused_slots):
        old_tok = tokenizer.reverse_vocab[slot]
        del tokenizer.vocab[old_tok]
        tokenizer.vocab[tok] = slot
        tokenizer.reverse_vocab[slot] = tok

    tokenizer._refresh_reverse_vocab()
    tokenizer.save(SILVER3_TOKENIZER_PATH)
    return len(needed_tokens)


def main():
    args = sys.argv[1:]
    resume_polish = "--resume" in args
    custom_epochs = None
    if "--epochs" in args:
        idx = args.index("--epochs")
        if idx + 1 < len(args):
            custom_epochs = int(args[idx + 1])

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(2028)
    rng = random.Random(2028)

    tokenizer = StarVWordIDTokenizer.load(SILVER3_TOKENIZER_PATH)
    added_vocab = ensure_sft_vocab_coverage(tokenizer)
    if added_vocab:
        print(f"Mapped {added_vocab} new Tamil literacy/SFT tokens into unused >=150000 slots (vocab={len(tokenizer.vocab)})", flush=True)
    src_ckpt_path = SILVER3_FINAL_PATH if (resume_polish and SILVER3_FINAL_PATH.exists()) else SILVER3_PRETRAINED_PATH
    ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=True)
    config = StarVSilver3Config(**dict(ckpt["config"]))
    model = StarVSilver3LLM(config)
    model.load_state_dict(ckpt["model_state"])

    train_records, heldout_records = build_silver3_conv_datasets()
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

    init_ho_loss, init_ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
    print(
        f"Starv Silver-3 (V4.1) Post-training (resume={resume_polish}) | train_samples={len(train_samples)} | heldout_samples={len(heldout_samples)} "
        f"| prompt_overlap=0 | conv_unk={unk_tok}/{total_tok} | start_heldout_loss={init_ho_loss:.4f} (ppl={init_ho_ppl:.2f})",
        flush=True,
    )

    epochs = custom_epochs if custom_epochs is not None else 7
    batch_size = 16
    lr = 2.4e-3 if resume_polish else 2.2e-3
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
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_tr_loss = float("inf")
    best_ho_loss = float("inf")
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        run_loss = 0.0
        run_tokens = 0
        for x, y in iter_length_bucketed_batches(train_samples, batch_size, pad_id, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits.view(-1, config.vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            valid = int((y != -100).sum().item())
            run_loss += float(loss.item()) * valid
            run_tokens += valid
            del logits, loss

        tr_loss = run_loss / max(1, run_tokens)
        ho_loss, ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_ppl": round(math.exp(min(tr_loss, 20)), 2),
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
                    "version": "v4.1",
                    "version_name": "Starv Silver-3",
                    "stage": "posttrained_250k_multilingual_qa",
                    "vocab_size": config.vocab_size,
                    "config": dict(ckpt["config"]),
                    "model_state": model.state_dict(),
                },
                SILVER3_FINAL_PATH,
            )

    total_sec = time.perf_counter() - t0
    report = {
        "version": "v4.1",
        "version_name": "Starv Silver-3",
        "stage": "posttrain_multilingual_qa",
        "model_path": str(SILVER3_FINAL_PATH.relative_to(PROJECT_ROOT)),
        "pretrained_path": str(SILVER3_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER3_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": dict(ckpt["config"]),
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
    SILVER3_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Starv Silver-3 final checkpoint -> {SILVER3_FINAL_PATH} (best_heldout_loss={best_ho_loss:.4f}) in {total_sec:.1f}s")


if __name__ == "__main__":
    main()
