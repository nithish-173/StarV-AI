import json
import re
import sys
import sysconfig
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.build_silver_v3_corpus import COMPOSITION_PARAGRAPHS
from learning.training.build_silver_v4_corpus import GOOGLE_EXTENDED_CONCEPTS

SILVER_V4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_tokenizer.json"
SILVER_V4_1_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_tokenizer.json"
SILVER_V4_1_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_pretrain.jsonl"
BRAIN_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"

# ==============================================================================
# Version 4.1 ('Starv Silver-3', 250,000 Word IDs / 2.5 Lakhs) Curated Articles
# Multi-domain: Google Concepts, English GK, Programming Languages, Tamil, Tanglish
# ==============================================================================

SILVER3_DOMAIN_ARTICLES = [
    {
        "source": "ai.google.dev",
        "topic": "Gemini Models, Vertex AI, Long Context, and Multimodal Reasoning",
        "text": (
            "Gemini multimodal models understand text, code, images, audio, and video natively inside one unified transformer.\n"
            "On Google Cloud, Vertex AI provides model tuning, evaluation pipelines, vector search embeddings, and Agent Builder workflows.\n"
            "Long-context attention lets assistants reason across entire codebases, dense technical documents, and connected conversation turns."
        ),
    },
    {
        "source": "workspace.google.com",
        "topic": "Google Workspace Docs, Sheets, Slides, Drive, Calendar, and Gmail Integration",
        "text": (
            "Google Workspace connects Docs, Sheets, Slides, Drive, Gmail, and Calendar under unified identity and OAuth permissions.\n"
            "Drive enforces granular viewer, commenter, and editor ACL roles while Gmail uses SPF, DKIM, and DMARC authentication against spoofing.\n"
            "Apps Script and Workspace APIs automate spreadsheet summaries, calendar scheduling, and structured document workflows safely."
        ),
    },
    {
        "source": "developer.android.com",
        "topic": "Android Architecture, Kotlin Coroutines, Jetpack Compose, and ADB Controls",
        "text": (
            "Modern Android applications pair Kotlin coroutines with Jetpack Compose declarative UI and ViewModel unidirectional data flow.\n"
            "Gradle coordinates modular builds while Android Debug Bridge manages encrypted wireless pairing, device authorization, and lifecycle intents.\n"
            "Room provides type-safe local SQLite persistence alongside WorkManager for battery-aware background scheduling."
        ),
    },
    {
        "source": "cloud.google.com",
        "topic": "Google Cloud Run, Cloud Spanner, Dataflow, Cloud Armor, and KMS Security",
        "text": (
            "Cloud Run scales stateless containers from zero to high traffic automatically over HTTP and gRPC endpoints.\n"
            "Cloud Spanner combines relational SQL schemas with globally distributed TrueTime transactions across multi-region clusters.\n"
            "Dataflow processes Apache Beam batch and streaming pipelines, while Cloud Armor and Cloud KMS enforce DDoS defense and hardware key rotation."
        ),
    },
    {
        "source": "maps.google.com",
        "topic": "Google Maps Platform, Geocoding, Routes API, and Open Tech Ecosystems",
        "text": (
            "Google Maps Platform exposes Geocoding, Places search, and Routes optimization APIs for real-time navigation telemetry.\n"
            "Google Cloud observability tools monitor traces, latency budgets, and error rates using OpenTelemetry collectors.\n"
            "Open tools such as gRPC, Protocol Buffers, Kubernetes, Istio, JAX, and Bazel connect distributed services across Linux and Windows systems."
        ),
    },
    {
        "source": "programming_languages",
        "topic": "Python, C, C++, and Java Core Paradigms",
        "text": (
            "Python emphasizes readable indentation, dynamic typing, generators, decorators, and isolated virtual environments for rapid software engineering.\n"
            "C provides deterministic manual memory layout with pointers, structs, and compact runtime overhead close to hardware.\n"
            "C++ adds RAII resource lifetimes, templates, smart pointers, and zero-cost abstractions, whereas Java targets portable JVM bytecode, interfaces, generics, and garbage-collected concurrency."
        ),
    },
    {
        "source": "programming_languages",
        "topic": "JavaScript, TypeScript, HTML, CSS, SQL, and Shell Automation",
        "text": (
            "HTML defines semantic document structure, CSS styles responsive grids and themes, and JavaScript drives asynchronous event loops with Promises and DOM updates.\n"
            "TypeScript adds static compile-time interfaces before emitting browser JavaScript bundles via Vite or ESBuild.\n"
            "SQL queries relational tables cleanly with SELECT, JOIN, WHERE, GROUP BY, and atomic transactions, while Bash and PowerShell automate pipelines across Linux and Windows terminals."
        ),
    },
    {
        "source": "general_knowledge",
        "topic": "Physics, Astronomy, Earth Geography, Chemistry, and Human Biology",
        "text": (
            "Classical mechanics describes force, momentum, and conservation of energy, while electromagnetism unifies electric fields, magnetic waves, and optics.\n"
            "Chemistry studies atomic orbitals, covalent and ionic bonds, acids, bases, and chemical reaction rates across the periodic table.\n"
            "In biology, cellular respiration converts glucose into ATP inside mitochondria while DNA encodes genetic proteins; Earth orbits the Sun across seven continents and five interconnected oceans."
        ),
    },
    {
        "source": "general_knowledge",
        "topic": "World History, Economics, Climate Science, and Reasoning Logic",
        "text": (
            "Clear reasoning evaluates premises step by step, checks boundary conditions, separates verified evidence from speculation, and states uncertainty honestly.\n"
            "Economics studies scarcity, supply and demand, productivity, trade, and sustainable resource allocation.\n"
            "Renewable solar, wind, and hydro systems lower carbon emissions alongside energy storage, conservation, and clean water stewardship."
        ),
    },
    {
        "source": "tamil_knowledge",
        "topic": "தமிழ் மொழி, கணினி அறிவியல் மற்றும் இயற்கை உரையாடல்",
        "text": (
            "தமிழ் உலகின் தொன்மையான செம்மொழிகளில் ஒன்றாகும். கணினி மற்றும் செயற்கை நுண்ணறிவுத் துறைகளில் தமிழ் சொற்களைத் தெளிவாகப் பயன்படுத்துவது மிகவும் பயனுள்ளது.\n"
            "சொற்களை இலக்கண முறைப்படி இணைத்து சரியான பொருள் தரும் வாக்கியங்களையும் பத்திகளையும் உருவாக்க முடியும்.\n"
            "பயனர்களின் கேள்விகளைக் கவனமாகப் புரிந்துகொண்டு எளிய தமிழிலும் தெளிவான நடையிலும் சரியான பதில்களை வழங்குவது சிறந்த உதவியாளரின் பண்பாகும்."
        ),
    },
    {
        "source": "tamil_science_and_coding",
        "topic": "தமிழில் நிரலாக்கம், இணையம் மற்றும் பொது அறிவு",
        "text": (
            "பைதான் மற்றும் ஜாவாஸ்கிரிப்ட் போன்ற நிரலாக்க மொழிகள் மென்பொருள் உருவாக்கத்திலும் தரவு அறிவியலிலும் பரவலாகப் பயன்படுகின்றன.\n"
            "தரவுத்தளங்களில் தகவல்களைப் பாதுகாப்பாகச் சேமிக்கவும் விரைவாகத் தேடவும் எஸ்கியூஎல் கட்டளைகள் உதவுகின்றன.\n"
            "சூரிய ஒளி, காற்றாலை போன்ற புதுப்பிக்கத்தக்க ஆற்றல்கள் சுற்றுச்சூழலைப் பாதுகாத்து நிலையான வளர்ச்சிக்கு வழிவகுக்கின்றன."
        ),
    },
    {
        "source": "tanglish_conversation",
        "topic": "Tanglish Natural Conversation, Coding Explanations, and Helpful Q&A",
        "text": (
            "Vanakkam! Epdi irukinga? Intha Starv Silver-3 model English, Tamil, Tanglish, programming languages, and general knowledge ellaame purinjikka train aaguthu.\n"
            "Words ellam sariya connect panni meaningful sentences and paragraphs create panrathu romba mukkiyam, appo thaan user kekkura question-ku correct answer kidaikkum.\n"
            "Python code ezhuthum pothu clean functions, clear variable names, and proper error handling use panna bugs kammi aagum; SQL queries-la index use panna speed romba fast-aa irukkum."
        ),
    },
    {
        "source": "tanglish_google_cloud",
        "topic": "Tanglish Google Cloud, Android, and AI Concepts",
        "text": (
            "Google Cloud-la Kubernetes, BigQuery, Cloud Run, and Firestore ellam scalable web apps build panna romba useful-aa irukku.\n"
            "Android app development-la Kotlin and Jetpack Compose use panni modern clean UI design pannalam, apparam safe-aa local storage-um manage pannalam.\n"
            "Namma daily conversation-la question clear-aa kekkum pothu AI sariyana context-oda step-by-step-aa correct answer explain pannum."
        ),
    },
]

# Extensive Tamil Unicode roots + grammatical inflection engine for rich authentic Tamil vocabulary
TAMIL_NOUN_ROOTS = [
    "தமிழ்", "மொழி", "கணினி", "அறிவு", "செயலி", "நிரல்", "தரவு", "வலை", "பக்கம்", "புத்தகம்",
    "நூல்", "கல்வி", "பள்ளி", "கல்லூரி", "பல்கலை", "மாணவர்", "ஆசிரியர்", "நண்பர்", "குடும்பம்", "மனிதன்",
    "உலகம்", "நாடு", "நகரம்", "கிராமம்", "வீடு", "வழி", "பாதை", "பயணம்", "நேரம்", "நாள்",
    "மாதம்", "ஆண்டு", "காலை", "மாலை", "இரவு", "பகல்", "சூரியன்", "நிலவு", "விண்மீன்", "வானம்",
    "பூமி", "நீர்", "காற்று", "நெருப்பு", "நிலம்", "கடல்", "ஆறு", "மலை", "காடு", "மரம்",
    "பூ", "காய்", "கனி", "இலை", "வேர்", "மழை", "மேகம்", "மின்னல்", "இடி", "பனி",
    "அறிவியல்", "கணிதம்", "இயற்பியல்", "வேதியியல்", "உயிரியல்", "மருத்துவம்", "வானியல்", "புவியியல்", "வரலாறு", "பொருளியல்",
    "பாதுகாப்பு", "நெறிமுறை", "அமைப்பு", "பயன்பாடு", "திறன்", "வேகம்", "சக்தி", "ஆற்றல்", "மின்சாரம்", "விளக்கு",
    "கருவி", "இயந்திரம்", "தொழில்நுட்பம்", "இணையம்", "தொலைபேசி", "திரை", "விசைப்பலகை", "நினைவகம்", "செயலிழை", "கோப்பு",
    "வாக்கியம்", "பத்தி", "சொல்", "எழுத்து", "பொருள்", "விளக்கம்", "கேள்வி", "பதில்", "உரையாடல்", "கருத்து",
    "திட்டம்", "பணி", "வெற்றி", "முயற்சி", "பயிற்சி", "அனுபவம்", "சிந்தனை", "கற்பனை", "உண்மை", "நன்மை",
    "வணக்கம்", "நன்றி", "மகிழ்ச்சி", "அமைதி", "நம்பிக்கை", "உதவி", "சிறப்பு", "வளர்ச்சி", "மாற்றம்", "பயன்",
    "விஞ்ஞானி", "பொறியாளர்", "மருத்துவர்", "எழுத்தாளர்", "கலைஞர்", "தலைவர்", "உழைப்பு", "சமூகம்", "பண்பாடு", "கலை",
    "இசை", "நடனம்", "ஓவியம்", "கவிதை", "கதை", "நாடகம்", "திரைப்படம்", "விளையாட்டு", "உணவு", "உடை",
    "உடல்", "மனம்", "கண்", "காது", "கை", "கால்", "தலை", "இதயம்", "மூளை", "இரத்தம்",
]

TAMIL_CASE_SUFFIXES = [
    "", "கள்", "ஐ", "ஆல்", "க்கு", "இல்", "இன்", "உடன்", "ஆக", "களின்", "களுக்கு", "களில்", "களை",
    "என்பது", "ஆகும்", "உள்ளது", "இல்லை", "பற்றி", "மூலம்", "போல", "விட", "மட்டும்",
]

TAMIL_VERB_BASES = [
    "படி", "எழுது", "பேசு", "கேள்", "பார்", "செய்", "நட", "ஓடு", "வா", "போ",
    "கொடு", "வாங்கு", "கற்று", "தெரி", "புரி", "நினை", "சிந்தி", "உருவாக்கு", "இணை", "பிரி",
    "சேர்", "மாற்று", "திற", "மூடு", "தேடு", "கண்டுபிடி", "விளக்கு", "சொல்", "அனுப்பு", "பெறு",
    "வளர்", "காப்பாற்று", "பாதுகா", "சரிபார்", "இயக்கு", "நிறுத்து", "தொடங்கு", "முடி", "உதவு", "பகிர்",
]

TAMIL_VERB_ENDINGS = [
    "த்தல்", "கிறது", "கிறேன்", "கிறோம்", "கிறீர்கள்", "கிறார்கள்", "த்தது", "த்தேன்", "த்தோம்",
    "ப்போம்", "வோம்", "வது", "லாம்", "ஆது", "பவர்", "தல்", "த்து", "க்க",
]

# Conversational Tamil standalone tokens
TAMIL_EXTRA_WORDS = [
    "வணக்கம்", "நன்றி", "எப்படி", "இருக்கிறீர்கள்", "நன்றாக", "இருக்கிறேன்", "சொல்லுங்கள்", "கேளுங்கள்", "புரிந்தது", "புரியவில்லை",
    "தெரியும்", "தெரியாது", "வேண்டும்", "வேண்டாம்", "மிகவும்", "கொஞ்சம்", "சரி", "தவறு", "ஆம்", "இல்லை",
    "இன்று", "நாளை", "நேற்று", "இப்போது", "பிறகு", "முன்பு", "எங்கே", "இங்கே", "அங்கே", "எப்போது",
    "ஏன்", "என்ன", "யார்", "எது", "எத்தனை", "எவ்வளவு", "மற்றும்", "அல்லது", "ஆனால்", "எனவே",
    "ஏனெனில்", "அதனால்", "இருந்தாலும்", "மேலும்", "அத்துடன்", "உடனே", "மெதுவாக", "விரைவாக", "தெளிவாக", "எளிமையாக",
    "முதலில்", "இரண்டாவதாக", "கடைசியாக", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு",
    "எட்டு", "ஒன்பது", "பத்து", "நூறு", "ஆயிரம்", "லட்சம்", "கோடி", "முழுவதும்", "பகுதி", "வகை",
]

# Curated Tanglish conversational & technical vocabulary + productive stems/suffixes
TANGLISH_BASE_WORDS = [
    "vanakkam", "nandri", "epdi", "eppadi", "irukinga", "irukken", "irukku", "irukka", "irunthuchu", "irukum",
    "sollunga", "sollu", "solren", "sonna", "sonnanga", "kekka", "kekkuranga", "kettanga", "kekkalam", "theriyum",
    "theriyala", "therinjikka", "purinjidhu", "puriyudhu", "puriyala", "purinjikonga", "nalla", "romba", "konjam",
    "neraya", "kammia", "kammi", "adhigam", "mukkiyam", "thevai", "theva", "venum", "vendam", "venuma",
    "pannu", "pannunga", "pannalam", "panren", "panninen", "pannuvom", "pannidalam", "aagum", "aagala", "aachu",
    "aana", "aanalum", "appo", "apparam", "ippo", "ippove", "inniku", "nalaiku", "nethu", "munnadi", "pinnadi",
    "inga", "anga", "enga", "engayum", "yaaru", "yaarukku", "enna", "ennathu", "edhu", "edhavadhu",
    "eppo", "evalo", "evvalavu", "yen", "yenna", "adhu", "idhu", "avanga", "ivanga", "namma",
    "naan", "nee", "neenga", "ellam", "ellaame", "ellorum", "oruthar", "rendu", "moonu", "naalu",
    "anju", "aaru", "ezhu", "ettu", "ombathu", "pathu", "nooru", "aayiram", "latcham", "kodi",
    "kandippa", "nichayama", "paravala", "paravailla", "kashtam", "easy", "easyaa", "fastaa", "slowaa", "sariya",
    "sariyana", "thappu", "thappana", "pudhu", "pazhaya", "periya", "chinna", "azhaga", "vegam", "vegama",
    "paakkalam", "paaru", "paarunga", "paarthen", "padikkalam", "padi", "padichittu", "ezhudhalam", "ezhudhu",
    "kattukkalam", "kattukka", "pesalam", "pesunga", "pesinen", "kudunga", "vaanga", "vanga", "ponga", "poittu",
    "kidaikkum", "kidaikkala", "theriyuma", "solluma", "irukkuma", "aaguma", "varum", "varala", "pogum", "pogala",
    "mudiyum", "mudiyala", "mudinjidhu", "aaramikkalam", "mudikkalam", "checkpanni", "testpanni", "runpanni",
    "buildpanni", "savepanni", "loadpanni", "connectpanni", "explainpannu", "helpannu", "samacharam", "vishayam",
    "kelvi", "badhil", "vilakkam", "vaarthai", "vaakkiyam", "kaththu", "valarchi", "nanban", "kudumbam", "velai",
]

TANGLISH_VERB_STEMS = [
    "panni", "solli", "paathu", "padichu", "ezhudhi", "kettu", "pesi", "kuduthu", "vaangi", "vandhu",
    "poitu", "udhavittu", "theedi", "kandupidichu", "maathi", "serthu", "pirichu", "therandhu", "moodi", "mudichu",
    "aaramichu", "kaththu", "purinju", "therinju", "ninaichu", "check", "run", "test", "debug", "build",
]

TANGLISH_CONJUGATIONS = [
    "konga", "kitta", "kittu", "duvom", "lam", "nga", "dhu", "chom", "changa", "tta", "tanga", "poma",
]

# English & Programming vocabulary seeds for multi-domain breadth
MULTIDOMAIN_ENGLISH_CODE_SEEDS = [
    # Google + Cloud + AI
    "Silver-3", "v4.1", "VertexAI", "Gemini", "LangGraph", "Dialogflow", "Apigee", "Anthos", "Spanner",
    "Bigtable", "Dataproc", "Dataflow", "PubSub", "Firestore", "Firebase", "Crashlytics", "CloudArmor", "CloudKMS",
    "CloudTrace", "CloudLogging", "SecretManager", "ArtifactRegistry", "Memorystore", "Filestore", "AlloyDB",
    "GoogleWorkspace", "GoogleSearch", "GoogleDrive", "GoogleDocs", "GoogleSheets", "GoogleSlides", "GoogleCalendar",
    "GoogleMaps", "Geocoding", "StreetView", "WebAssembly", "WebGPU", "WebRTC", "ServiceWorker", "IndexedDB",
    "JetpackCompose", "ViewModel", "LiveData", "Coroutines", "WorkManager", "Ktor", "Gradle", "Kotlin",
    "OpenTelemetry", "Protobuf", "gRPC", "Istio", "Envoy", "Kubernetes", "Helm", "Terraform", "Colab", "Kaggle",
    "JAX", "Flax", "Optax", "TensorRT", "ONNX", "DeepMind", "Waymo", "AndroidStudio", "Chromebook",
    # Programming Languages
    "pythonic", "pyproject", "asyncio", "awaitable", "dataclass", "metaclass", "generator", "comprehension",
    "typehint", "pydantic", "pytest", "uvicorn", "fastapi", "starlette", "sqlite3", "msvcrt", "fcntl",
    "nullptr", "constexpr", "decltype", "namespace", "vector", "unordered_map", "unique_ptr", "shared_ptr",
    "sizeof", "malloc", "calloc", "realloc", "typedef", "volatile", "struct", "union", "enum", "pragma",
    "ArrayList", "HashMap", "ConcurrentHashMap", "CompletableFuture", "Runnable", "Callable", "Predicate",
    "Optional", "Record", "Sealed", "Javadoc", "Maven", "SpringBoot",
    "addEventListener", "querySelector", "localStorage", "sessionStorage", "useEffect", "useCallback", "useState",
    "useRef", "useContext", "flexbox", "grid-template", "viewport", "keyframes", "pseudo-class",
    "PostgreSQL", "SQLite", "PRIMARY", "FOREIGN", "CONSTRAINT", "AUTOINCREMENT", "COALESCE", "EXPLAIN",
    "subquery", "windowing", "materialized", "idempotent", "rollback", "deadlock", "isolation", "serializable",
    "chmod", "chown", "grep", "awk", "sed", "xargs", "systemctl", "journalctl", "pwsh", "ExecutionPolicy",
    # General Knowledge
    "thermodynamics", "electromagnetism", "photosynthesis", "mitochondria", "chromosome", "nucleotide",
    "astrobiology", "exoplanet", "supernova", "nebula", "magnetosphere", "plate-tectonics", "troposphere",
    "stratosphere", "hydrosphere", "ecosystem", "biodiversity", "macroeconomics", "microeconomics",
    "inflation", "amortization", "epidemiology", "immunology", "pharmacology", "neuroplasticity",
    "deductive", "inductive", "abductive", "syllogism", "counterfactual", "causality", "correlation",
]

TEMPLATES_22 = (
    (
        "{w0} connects {w1}, {w2}, and {w3} while {w4} supports {w5}, {w6}, and {w7} across {w8}, {w9}, and {w10}. "
        "Because {w11} clarifies {w12} and {w13}, joining {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, and {w20} explains {w21}."
    ),
    (
        "In conversation, {w0} relates {w1} to {w2} as {w3} bridges {w4}, {w5}, {w6}, and {w7} alongside {w8}, {w9}, and {w10}. "
        "Therefore, combining {w11}, {w12}, and {w13} with {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, and {w20} strengthens {w21}."
    ),
    (
        "தமிழ் உரையாடலில் {w0}, {w1}, {w2}, {w3}, {w4} ஆகிய சொற்கள் {w5}, {w6}, {w7}, {w8}, {w9}, {w10} கருத்துகளை இணைக்கின்றன. "
        "மேலும் {w11}, {w12}, {w13}, {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, {w20} வழியாக {w21} தெளிவாக விளக்கப்படுகிறது."
    ),
    (
        "Tanglish conversation-la {w0}, {w1}, {w2}, {w3} ellam {w4}, {w5}, {w6}, {w7}, {w8}, {w9}, {w10} oda connect aagum. "
        "Athanaala {w11}, {w12}, {w13}, {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, {w20} serthu {w21} correct-aa answer pannalam."
    ),
)


def _generate_tamil_lexicon() -> list[str]:
    words: list[str] = []
    words.extend(TAMIL_EXTRA_WORDS)
    for noun in TAMIL_NOUN_ROOTS:
        words.append(noun)
        for suf in TAMIL_CASE_SUFFIXES:
            if suf:
                words.append(f"{noun}{suf}")
    for verb in TAMIL_VERB_BASES:
        words.append(verb)
        for end in TAMIL_VERB_ENDINGS:
            words.append(f"{verb}{end}")
    return words


def _generate_tanglish_lexicon() -> list[str]:
    words: list[str] = list(TANGLISH_BASE_WORDS)
    for stem in TANGLISH_VERB_STEMS:
        words.append(stem)
        for conj in TANGLISH_CONJUGATIONS:
            words.append(f"{stem}{conj}")
    # Add useful tech + Tamil suffix hybrids (common Tanglish patterns)
    tech_roots = [
        "code", "file", "data", "server", "client", "query", "model", "token", "python", "java",
        "sql", "script", "app", "cloud", "bug", "error", "test", "build", "api", "memory",
        "chat", "voice", "search", "folder", "table", "index", "loop", "function", "class", "branch",
    ]
    for tr in tech_roots:
        for suf in ("aa", "la", "ku", "oda", "um", "aana", "panna", "pannu", "pannunga"):
            words.append(f"{tr}{suf}")
    return words


def _generate_morphological_english_words() -> list[str]:
    """Generate clean, legitimate English inflections and programming compound tokens offline."""
    stems = [
        "analyze", "compile", "execute", "render", "validate", "serialize", "deserialize", "normalize",
        "tokenize", "partition", "aggregate", "transform", "orchestrate", "synchronize", "encrypt", "decrypt",
        "authenticate", "authorize", "deploy", "monitor", "evaluate", "calibrate", "optimize", "benchmark",
        "schedule", "dispatch", "connect", "compose", "explain", "clarify", "summarize", "translate",
        "reason", "verify", "inspect", "restore", "backup", "rollback", "migrate", "refactor",
        "configure", "provision", "containerize", "cluster", "federate", "paginate", "filter", "index",
        "cache", "stream", "buffer", "encode", "decode", "parse", "format", "resolve",
        "compute", "calculate", "measure", "estimate", "observe", "predict", "classify", "cluster",
        "discover", "learn", "adapt", "improve", "teach", "guide", "assist", "respond",
        "balance", "stabilize", "secure", "isolate", "protect", "audit", "govern", "document",
        "structure", "organize", "navigate", "visualize", "diagram", "compare", "contrast", "highlight",
        "expand", "extend", "preserve", "retain", "conserve", "harvest", "cultivate", "educate",
        "research", "invent", "engineer", "design", "architect", "construct", "fabricate", "assemble",
        "transport", "communicate", "collaborate", "coordinate", "moderate", "facilitate", "integrate", "combine",
    ]
    suffixes = ("", "s", "d", "ed", "ing", "er", "ers", "tion", "tions", "able", "ment", "ments")
    out: list[str] = []
    for st in stems:
        base = st[:-1] if st.endswith("e") else st
        out.append(st)
        out.append(st.capitalize())
        for suf in suffixes:
            if not suf:
                continue
            cand = (base + suf) if (st.endswith("e") and suf[0] in "aeiou") else (st + suf)
            out.append(cand)
            out.append(cand.capitalize())
    return out


def gather_next_100k_words(existing_vocab: dict[str, int], seed_texts: list[str], needed_count: int = 100000) -> list[str]:
    """Collect exact 100,000 unique clean Word IDs beyond the 150,000 V4 vocabulary."""
    clean_alpha = re.compile(r"^[A-Za-z][A-Za-z0-9_'-]{1,28}$")
    vowel_re = re.compile(r"[aeiouyAEIOUY]")

    ordered: list[str] = []
    seen = set(existing_vocab.keys())

    def _add(word: str):
        if len(ordered) >= needed_count:
            return
        w = str(word or "").strip()
        if not w or len(w) > 36:
            return
        # Ensure every added vocabulary item is atomic under StarVWordIDTokenizer.split_words
        parts = StarVWordIDTokenizer.split_words(w)
        for part in parts:
            if len(ordered) >= needed_count:
                return
            if part and part not in seen and StarVWordIDTokenizer.split_words(part) == [part]:
                seen.add(part)
                ordered.append(part)

    # 1. All tokens from Silver-3 multi-domain articles & curated seeds (English, Tamil, Tanglish, Code, Google, GK)
    for txt in seed_texts:
        for tok in StarVWordIDTokenizer.split_words(txt):
            _add(tok)
            if tok.isascii() and tok.isalpha() and tok.lower() != tok:
                _add(tok.lower())

    for w in MULTIDOMAIN_ENGLISH_CODE_SEEDS:
        for part in StarVWordIDTokenizer.split_words(w):
            _add(part)
            if part.isascii() and part.isalpha() and part.lower() != part:
                _add(part.lower())

    # 2. Tamil Unicode whole words (~4,500+ rich inflected Tamil forms)
    for tw in _generate_tamil_lexicon():
        for part in StarVWordIDTokenizer.split_words(tw):
            _add(part)

    # 3. Tanglish natural words & tech hybrids
    for tgw in _generate_tanglish_lexicon():
        _add(tgw)
        _add(tgw.capitalize())

    # 4. Morphological English & software vocabulary
    for mw in _generate_morphological_english_words():
        _add(mw)

    # 5. Clean tokens harvested offline from Python 3.12 stdlib + purelib + Docs (case-preserved + identifiers)
    freq: Counter[str] = Counter()
    roots = [
        Path(sysconfig.get_path("stdlib")),
        Path(sysconfig.get_path("purelib")),
    ]
    py_docs = Path(sys.base_prefix) / "Doc" / "html"
    if py_docs.is_dir():
        roots.append(py_docs)

    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix not in (".py", ".pyi", ".md", ".rst", ".txt", ".html") or "__pycache__" in p.parts:
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for tok in StarVWordIDTokenizer.split_words(src):
                if len(tok) >= 2 and tok.isalpha() and vowel_re.search(tok):
                    freq[tok] += 1

    for tok, _ in freq.most_common():
        if len(ordered) >= needed_count:
            break
        _add(tok)
        if tok.isalpha() and tok.lower() != tok:
            _add(tok.lower())

    # 6. Additional clean capitalized/uppercase/identifier/compound forms from already-known real words to reach exact 100,000
    if len(ordered) < needed_count:
        alpha_pool = [
            w for w in list(existing_vocab.keys()) + list(ordered)
            if w.isascii() and w.isalpha() and 2 <= len(w) <= 18
        ]
        # Capitalized sentence-initial variants
        for w in alpha_pool:
            if len(ordered) >= needed_count:
                break
            _add(w.capitalize())
        # Common English technical/conversational suffixes & prefixes
        prefixes = ("re", "pre", "un", "non", "auto", "multi", "sub", "inter", "micro", "macro")
        suffixes = ("ly", "ness", "ity", "ize", "able", "less", "ful", "ing", "ed", "s")
        for pref in prefixes:
            if len(ordered) >= needed_count:
                break
            for w in alpha_pool:
                if w.islower() and 3 <= len(w) <= 12:
                    _add(f"{pref}{w}")
                    if len(ordered) >= needed_count:
                        break
        for suf in suffixes:
            if len(ordered) >= needed_count:
                break
            for w in alpha_pool:
                if w.islower() and 3 <= len(w) <= 12:
                    _add(f"{w}{suf}")
                    if len(ordered) >= needed_count:
                        break
        # Title / Uppercase constant forms for code & headings
        for w in alpha_pool:
            if len(ordered) >= needed_count:
                break
            _add(w.upper())

    return ordered[:needed_count]


def build_silver_v4_1_pretrain_corpus(tokenizer: StarVWordIDTokenizer):
    """Build natural multi-domain prose + complete 250K Word-ID connection sweep."""
    docs: list[dict[str, str]] = []
    seen_texts: set[str] = set()

    def _add_doc(source: str, topic: str, text: str) -> None:
        cleaned = " ".join(str(text).split())
        if len(cleaned) < 12 or cleaned in seen_texts:
            return
        seen_texts.add(cleaned)
        docs.append({"source": source, "topic": topic, "text": cleaned})

    for topic, text in COMPOSITION_PARAGRAPHS:
        _add_doc("composition_guide", topic, text)

    for article in GOOGLE_EXTENDED_CONCEPTS + SILVER3_DOMAIN_ARTICLES:
        _add_doc(article["source"], article["topic"], article["text"])
        paras = [p.strip() for p in re.split(r"\n+", article["text"]) if p.strip()]
        for idx, para in enumerate(paras, start=1):
            _add_doc(article["source"], f"{article['topic']} (part {idx})", para)

    if BRAIN_PRETRAIN_CORPUS_PATH.exists():
        with BRAIN_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as h:
            for line in h:
                if not line.strip():
                    continue
                rec = json.loads(line)
                _add_doc(rec.get("source", "pretrain"), rec.get("topic", "general"), rec.get("text", ""))

    covered_ids = set(tokenizer.special_tokens.values())
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        covered_ids.update(tokenizer.encode(txt, add_bos=False, add_eos=False))

    non_special_ids = sorted(
        tid for tok, tid in tokenizer.vocab.items()
        if tok not in tokenizer.special_tokens
    )
    uncovered_words = [
        tokenizer.reverse_vocab[tid]
        for tid in non_special_ids
        if tid not in covered_ids
    ]

    group_size = 22
    num_templates = len(TEMPLATES_22)
    num_groups = (len(uncovered_words) + group_size - 1) // group_size
    fallback_pool = ["StarV", "sentence", "தமிழ்", "Tanglish", "Python", "knowledge"]

    for g_idx in range(num_groups):
        chunk = uncovered_words[g_idx * group_size : (g_idx + 1) * group_size]
        pad_i = 0
        while len(chunk) < group_size:
            chunk.append(fallback_pool[pad_i % len(fallback_pool)])
            pad_i += 1
        # Choose Tamil or Tanglish template when Tamil/Tanglish terms lead the group
        if any("\u0b80" <= ch <= "\u0bff" for ch in "".join(chunk[:4])):
            tpl = TEMPLATES_22[2]
        elif g_idx % 4 == 3:
            tpl = TEMPLATES_22[3]
        else:
            tpl = TEMPLATES_22[g_idx % num_templates]
        mapping = {f"w{i}": chunk[i] for i in range(group_size)}
        docs.append(
            {
                "source": "word_connection_sweep",
                "topic": "",
                "text": tpl.format(**mapping),
            }
        )

    final_covered = set()
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        final_covered.update(tokenizer.encode(txt, add_bos=False, add_eos=False))
    missing_ids = [tid for tid in non_special_ids if tid not in final_covered]

    SILVER_V4_1_PRETRAIN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER_V4_1_PRETRAIN_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return docs, len(non_special_ids), len(non_special_ids) - len(missing_ids), missing_ids


def main():
    tok = StarVWordIDTokenizer.load(SILVER_V4_TOKENIZER_PATH)
    base_snapshot = dict(tok.vocab)
    if len(base_snapshot) != 150000:
        raise RuntimeError(f"Expected 150,000 V4 base tokens, found {len(base_snapshot)}.")

    seed_texts = [f"{a['topic']} {a['text']}" for a in SILVER3_DOMAIN_ARTICLES]
    next_words = gather_next_100k_words(base_snapshot, seed_texts, needed_count=100000)
    total_vocab = tok.extend_vocabulary(next_words, target_vocab_size=250000)
    if total_vocab != 250000:
        raise RuntimeError(f"Expected exact 250,000-word vocabulary, got {total_vocab}.")

    for k, v in base_snapshot.items():
        if tok.vocab.get(k) != v:
            raise AssertionError(f"V4 token ID changed for {k!r}: {v} -> {tok.vocab.get(k)}")

    tok.save(SILVER_V4_1_TOKENIZER_PATH)
    docs, total_non_special, covered_count, missing_ids = build_silver_v4_1_pretrain_corpus(tok)

    print(f"Starv Silver-3 (v4.1) 250K tokenizer saved: {SILVER_V4_1_TOKENIZER_PATH} (vocab_size={total_vocab})")
    print(f"Preserved V4 IDs: {len(base_snapshot)} | Added new Word IDs: {total_vocab - len(base_snapshot)}")
    print(f"Pre-training docs written: {len(docs)} -> {SILVER_V4_1_PRETRAIN_CORPUS_PATH}")
    print(
        f"Vocabulary ID coverage in corpus: {covered_count}/{total_non_special} "
        f"({100.0 * covered_count / max(1, total_non_special):.2f}%), missing={len(missing_ids)}"
    )


if __name__ == "__main__":
    main()
