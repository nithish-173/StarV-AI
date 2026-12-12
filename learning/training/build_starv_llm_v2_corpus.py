import json
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from learning.training.train_starv_llm import build_training_corpus

CORPUS_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_corpus.jsonl"
CORPUS_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_heldout.jsonl"
CORPUS_SUMMARY_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_summary.json"


# Curated everyday conversation & normal assistant interaction turns
CONVERSATION_PAIRS = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi there", "Hi! What would you like to talk about or work on today?"),
    ("Good morning", "Good morning! Hope your day is off to a great start. What can I help with?"),
    ("Good afternoon", "Good afternoon! How can I assist you right now?"),
    ("Good evening", "Good evening! Let me know what you need help with tonight."),
    ("How are you doing?", "I am doing well and running locally on your machine. How can I help you?"),
    ("Thank you so much", "You are very welcome! Let me know anytime you need help with another task."),
    ("Thanks for explaining that", "Glad that helped! Feel free to ask if you want an example or a deeper dive."),
    ("Goodbye for now", "Goodbye! Everything stays safe on your local system until you return."),
    ("Can we talk normally?", "Of course. Ask anything in plain language, whether it is everyday conversation, study topics, or technical tasks."),
    ("Can you explain things simply?", "Yes. Tell me the topic you have in mind and I will explain it clearly using everyday words."),
    ("Wait, what did you mean by that?", "Let me rephrase that more clearly with a concrete example. Which part felt unclear?"),
    ("Can you summarize our plan in three bullets?", "Sure: 1) Confirm the goal, 2) Break the work into safe verified steps, and 3) Test before finishing."),
    ("I feel stuck on this problem", "Let us slow down and break it into one small check at a time. Tell me what you expected and what actually happened."),
    ("What should I focus on first today?", "Start with the highest-impact task that blocks other work, finish one clean milestone, and then review before switching."),
    ("How do I write a polite follow-up email?", "Keep it brief: thank the person, state the exact question or deadline clearly, and offer a simple next step."),
    ("Can you give me a quick study tip?", "Test yourself from memory after reading a short section, then review only the parts you missed."),
    ("I need help organizing my notes", "Group notes by topic, write a one-line summary at the top of each note, and highlight open questions to revisit."),
    ("What makes communication clear?", "Clear communication uses short sentences, concrete examples, one main idea per paragraph, and explicit next actions."),
    ("How can I make better daily habits?", "Start small enough that you can finish even on a busy day, attach the habit to an existing routine, and track streaks calmly."),
    ("Could you double-check my thinking?", "Happily. Share your assumptions, constraints, and goal, and I will check for gaps or edge cases."),
    ("Why is honesty important for an AI assistant?", "Honest answers prevent silent mistakes. When verified facts are missing, saying what is unknown protects your decisions."),
    ("What do you do when you are not sure?", "I check local knowledge first, respect memory permissions, and tell you clearly when something needs research or confirmation."),
    ("Are you connected to external AI APIs?", "No. StarV runs locally using local PyTorch models, local knowledge, and your permission-controlled tools."),
    ("Where is my personal data stored?", "Your data, memory, and conversations stay in your local StarV workspace unless you explicitly enable web research."),
    ("Can I control what gets remembered?", "Yes. StarV separates Knowledge, Family, Personal, and Task memory with owner permissions and opt-in training consent."),
    ("What happens to temporary task notes?", "Task Memory requires an explicit expiry time so temporary execution context stops being recalled once expired."),
    ("Why do family memories require an invitation?", "Family Memory protects household privacy by granting shared access only after an owner invites and the member accepts."),
    ("Will my private notes be used to train models automatically?", "No. Every memory entry defaults to model_training set to false and requires explicit per-entry owner consent."),
    ("How should I ask for code help?", "Share the file name, the goal, the exact error message if any, and what you already tried."),
    ("Compare speed and safety in engineering", "Speed delivers features quickly, while safety adds verification and rollback paths so small bugs never corrupt important data."),
    ("Give me a short morning checklist", "Drink water, review top three priorities, check calendar constraints, and begin the hardest focused block first."),
    ("How do I stay calm under pressure?", "Take two slow breaths, write down what is actually urgent versus noise, and handle one concrete action first."),
    ("What does step-by-step mean?", "It means solving one verified sub-task in order rather than guessing multiple unverified changes at once."),
    ("Can you rewrite a message to sound professional?", "Yes. Paste your draft and tell me your audience, and I will make it clear, polite, and concise."),
    ("What is a good way to compare two options?", "List must-have requirements first, compare cost, risk, maintenance effort, and reversibility side by side."),
    ("Why take backups before making changes?", "Backups preserve known-good state so any unexpected defect or regression can be rolled back byte-for-byte."),
    ("How do I learn a complex topic faster?", "Understand the core mental model first, build one small working example, and explain it aloud in simple language."),
    ("What is the difference between hearing and listening?", "Hearing perceives sound passively, while active listening focuses on understanding intent, asking clarifying questions, and confirming."),
    ("Tell me a practical productivity rule", "Protect uninterrupted blocks for deep work and batch small administrative messages into scheduled check-ins."),
    ("What if two people disagree on a design?", "Write down the measurable criteria both sides care about and test the simplest prototype against those criteria."),
    ("How do I write a clear bug report?", "Include exact steps to reproduce, expected behavior, observed behavior, error text, and environment details."),
    ("What makes a question easy to answer?", "Specific scope, relevant background facts, constraints, and what output format would help you most."),
    ("Can you help me brainstorm ideas?", "Sure! Tell me the topic, target audience, and constraints, and we will generate practical options together."),
    ("How should I finish a workday cleanly?", "Note where you stopped, verify nothing half-broken was left behind, and list the first step for tomorrow."),
    ("Why break large projects into batches?", "Small batches limit risk, speed up verification, and let you approve each stage before moving forward."),
    (
        "[Relevant long-term memory]\n[personal] 'User prefers concise explanations with practical examples'\n[End long-term memory]\n\nExplain caching.",
        "Caching stores frequently accessed data in faster storage so repeated reads finish quickly instead of recomputing everything.",
    ),
    (
        "[Previous context]\nUser: What is latency?\nAI: Latency is the time delay between sending a request and receiving the first response.\n[End context]\nUser question: Give an everyday example.",
        "Ordering coffee and waiting from the moment you pay until your cup is handed to you is an everyday example of latency.",
    ),
    (
        "[Previous context]\nUser: What is a backup?\nAI: A backup is a preserved copy of files used to recover from loss or mistakes.\n[End context]\nUser question: Why test a backup?",
        "Testing a backup confirms the copy is readable, complete, and actually able to restore data before an emergency happens.",
    ),
    (
        "[Previous context]\nUser: What is encryption?\nAI: Encryption scrambles readable text into ciphertext using a secret key.\n[End context]\nUser question: Explain that more simply.",
        "In simple words, encryption locks a message in a puzzle box that only someone with the matching key can open.",
    ),
    ("Can you check my grammar in a short paragraph?", "Yes! Paste the paragraph and tell me whether you prefer a friendly, casual, or formal tone."),
    ("What is a polite way to reschedule a meeting?", "Thank the person for their time, apologize briefly for the change, and propose two concrete alternative times."),
    ("How can I stop procrastinating on a tough task?", "Shrink the first step down to five minutes of work—starting small removes the mental friction quickly."),
    ("What makes a team run smoothly?", "Clear ownership, honest communication about blockers early, shared checklists, and respecting everyone's time."),
    ("How should I prepare for a technical interview?", "Review core fundamentals, practice explaining trade-offs aloud step by step, and walk through real projects you built."),
    ("What is the best way to take meeting notes?", "Write only key context, decisions agreed upon, named action owners, and exact target dates."),
    ("Why do people say sleep improves problem solving?", "Rest consolidates memory patterns and clears fatigue so you notice subtle mistakes quickly the next morning."),
    ("What should I do if I receive a suspicious link?", "Do not click or enter credentials; verify the sender through an independent trusted channel first."),
    ("How can I explain a budget cut kindly?", "Be honest about limits, protect highest-priority essentials first, and invite practical alternatives."),
    ("Give me three tips for reading dense textbooks.", "Skim headings first, convert each subheading into a question, and write a two-sentence summary per section in your own words."),
    ("How do I write better instructions for someone else?", "Number the steps in exact execution order, define inputs upfront, and state how to verify completion."),
    ("What is a quick way to stay hydrated and energetic?", "Keep water near your desk, take short movement breaks between deep work blocks, and eat balanced meals."),
    ("Can you help me organize a household chore list?", "Sure! Divide chores into daily resets, weekly tasks, and monthly maintenance so nothing piles up."),
    ("How do I balance work, family, and personal rest?", "Protect clear stopping hours, give focused attention to family when together, and schedule recovery before burnout hits."),
]


# Domain knowledge catalog: (domain, concept, definition, mechanism, example, tip, comparison)
CONCEPT_CATALOG = [
    # --- Everyday Conversation & Communication ---
    ("conversation_daily", "Active Listening",
     "Active listening means focusing completely on the speaker, reflecting key points accurately, and verifying understanding before replying.",
     "It combines undivided attention, clarifying questions, brief paraphrasing, and withholding premature interruptions.",
     "Paraphrasing a teammate's deadline concern before proposing a schedule adjustment builds mutual clarity.",
     "Avoid planning your rebuttal while the other person is still finishing their sentence.",
     "Unlike passive hearing, active listening confirms shared meaning and reduces follow-up confusion."),
    ("conversation_daily", "Clear Question Framing",
     "Clear question framing states the goal, relevant context, and constraints upfront so answers hit the real problem quickly.",
     "By naming inputs, desired outcomes, and boundaries, the responder avoids guessing unstated requirements.",
     "Asking how to speed up a slow SQLite query with 50,000 rows beats asking why databases feel slow.",
     "Include one concrete example whenever a phrase could carry multiple interpretations.",
     "Well-framed questions take ten extra seconds to write and save minutes of back-and-forth clarification."),
    ("conversation_daily", "Constructive Feedback",
     "Constructive feedback addresses specific observable actions and practical improvements rather than personal traits.",
     "Effective feedback states what happened, why it matters, and one concrete change to test next time.",
     "Pointing out that a report lacks summary metrics and suggesting a top table keeps review helpful.",
     "Deliver critical feedback privately, calmly, and paired with clear acceptance criteria.",
     "Constructive feedback builds capability, whereas vague criticism leaves people guessing what to fix."),
    ("conversation_daily", "Step-by-Step Explanation",
     "A step-by-step explanation breaks a complex idea or task into ordered, verifiable stages from start to finish.",
     "Each stage introduces one concept or action, states why it matters, and connects directly to the next stage.",
     "Walking through reading a config file, validating fields, and saving output prevents skipped checks.",
     "Keep every step focused on a single purpose so readers can follow and verify as they go.",
     "Sequential steps trade brief prose for high reliability compared with dense single-paragraph summaries."),
    ("conversation_daily", "Everyday Summarization",
     "Summarization distills long notes, articles, or discussions down to core decisions, facts, and open action items.",
     "It filters repeated details while retaining numbers, constraints, owners, and unresolved questions.",
     "Turning a thirty-minute meeting transcript into four decisions and three dated next steps.",
     "Never omit caveats or conditions that reverse a summary claim under special cases.",
     "A good summary preserves accuracy in brief form, unlike vague headlines that drop key limits."),
    ("conversation_daily", "Polite Disagreement",
     "Polite disagreement questions an idea using evidence and respect without escalating into personal conflict.",
     "It acknowledges valid parts of the other view first, then presents measurable trade-offs or facts.",
     "Agreeing on the launch date while sharing test evidence showing why a feature needs another day.",
     "Compare options against shared goals instead of framing debates as winning or losing.",
     "Respectful disagreement strengthens decisions, while silent compliance hides preventable errors."),
    ("conversation_daily", "Setting Expectations",
     "Setting expectations means clearly stating scope, timing, dependencies, and what done looks like before work begins.",
     "Explicit boundaries align everyone on deliverables, constraints, and review checkpoints early.",
     "Confirming whether a user wants a read-only plan first or direct code changes prevents surprises.",
     "Reconfirm expectations whenever requirements shift mid-task.",
     "Written expectations protect collaboration far better than unspoken assumptions."),
    ("conversation_daily", "Brainstorming",
     "Brainstorming generates diverse candidate ideas freely before filtering them against cost, time, and feasibility.",
     "Separating idea generation from critical pruning lets unusual yet useful approaches surface first.",
     "Listing ten ways to automate morning reminders before picking the simplest local timer.",
     "Capture rough ideas without judging prematurely, then rank the shortlist objectively.",
     "Divergent brainstorming expands choices first, whereas evaluation narrows down to the strongest plan."),

    # --- StarV Architecture ---
    ("starv_architecture", "StarV Assistant Architecture",
     "StarV is a local-first AI assistant combining local PyTorch language models, structured memory, knowledge retrieval, and safety-gated tools.",
     "Requests pass through routing, security and permission validation, orchestrator planning, optional user approval, execution, and verification.",
     "Asking a study question answers locally, whereas modifying files triggers explicit approval and checkpoints.",
     "Always verify permission boundaries before granting file, shell, or web access.",
     "Unlike cloud-only assistants, StarV keeps inference, memory, and audit trails private on your device."),
    ("starv_architecture", "Knowledge Memory Domain",
     "Knowledge Memory stores durable, factual reference items that are intended to be searched and verified cleanly.",
     "Entries keep provenance metadata including owner, source, timestamps, and explicit training consent status.",
     "Promoting a validated definition from unknown-question research into Knowledge Memory for future local answers.",
     "Verify accuracy and source quality before promoting unreviewed notes into Knowledge Memory.",
     "Unlike temporary Task Memory, Knowledge Memory persists indefinitely unless curated or forgotten."),
    ("starv_architecture", "Family Memory Domain",
     "Family Memory enables controlled memory sharing exclusively among members who belong to an accepted family group.",
     "Group owners send invitations that start pending and unlock shared access only after verified member acceptance.",
     "Sharing household appliance notes with accepted family members while keeping Personal Memory isolated.",
     "Revoke stale memberships immediately when household sharing access is no longer needed.",
     "Family Memory grants group-scoped visibility, unlike Personal Memory which stays strictly private to one owner."),
    ("starv_architecture", "Personal Memory Domain",
     "Personal Memory isolates private user notes, preferences, and experiences strictly to the verified owner and permitted agent.",
     "Every read validates owner_id, agent_id, visibility equals private, and storage permission flags before returning records.",
     "Storing personal study goals so another local user account or agent cannot read them.",
     "Never weaken owner identity checks or fall back to unscoped memory reads.",
     "Personal Memory sits alongside the five cognitive categories rather than collapsing them together."),
    ("starv_architecture", "Task Memory Domain",
     "Task Memory holds temporary workflow context and operational state configured with an explicit expiration timestamp.",
     "Each entry requires a future expires_at or positive ttl_seconds at creation time and stops recalling once expired.",
     "Tracking intermediate build steps for one afternoon with a four-hour expiry followed by later controlled purge.",
     "Never invent a silent global default expiry when creating Task Memory entries.",
     "Logical expiry blocks recall immediately at expiry time, while physical purge runs separately on explicit command."),
    ("starv_architecture", "Training Consent Governance",
     "Training consent controls whether an individual memory entry may ever be used as training data for model updates.",
     "Every memory defaults to model_training false, records explicit opt-in actor and timestamp, and separates recall from training eligibility.",
     "Granting training consent on one curated Q&A memory while leaving private notes opted out and still recallable.",
     "Audit revocation history and verify model_training true is never required for ordinary chat recall.",
     "Per-entry opt-in consent protects privacy far better than global implicit data collection."),
    ("starv_architecture", "Checkpointed Task Execution",
     "Checkpointed execution saves durable task stage markers so interrupted operations never blindly replay risky side effects.",
     "Before side effects run, StarV writes validated JSON checkpoints and failure markers under lock-protected storage.",
     "Recording reconciliation_required if an external device action crashes mid-step so restart waits for review.",
     "Never delete active failure markers without first reconciling real-world state.",
     "Checkpointed managers guard against duplicate execution compared with stateless retry loops."),
    ("starv_architecture", "Self-Development Governance",
     "StarV Self-Development V2 inspects Python ASTs, plans impact, fingerprints diffs with SHA256, requires owner approval, and creates verified backups.",
     "Protected models, tokenizers, datasets, security managers, and runtime stores are blocked from automated modification.",
     "Preparing a verified backup and running rollback readiness checks before any approved file edit executes.",
     "Inspect downstream dependents before approving core module changes.",
     "Single-use fingerprinted approvals with rollback verification prevent silent unauthorized code drift."),
    ("starv_architecture", "Eco-AI Resource Monitoring",
     "Eco-AI measures local hardware resource usage including CPU, RAM, GPU activity, battery drain, package energy, and estimated water footprint.",
     "Collectors report available telemetry honestly alongside completeness metadata when a sensor or driver is unavailable.",
     "Checking local RAM headroom and battery draw before starting a CPU model training job.",
     "Verify sensor availability fields rather than assuming zero means empty usage.",
     "Honest completeness-tracked telemetry helps monitor energy impact without fabricated numbers."),

    # --- Computing, Hardware, OS & Networking ---
    ("computing_os_net", "Central Processing Unit",
     "The Central Processing Unit (CPU) fetches, decodes, and executes program instructions using arithmetic and control logic.",
     "Modern CPUs combine multiple cores, pipelining, branch prediction, and fast L1/L2/L3 caches near execution units.",
     "Running Python loops, file parsing, and OS scheduling smoothly across eight logical threads.",
     "Watch single-thread bottlenecks alongside multi-core usage when profiling slow tools.",
     "CPUs excel at low-latency branching logic, whereas GPUs maximize massive parallel matrix math."),
    ("computing_os_net", "Random Access Memory",
     "Random Access Memory (RAM) provides fast volatile working storage for active programs and operating system data.",
     "The CPU reads memory addresses directly in nanoseconds, and contents clear when power turns off.",
     "Holding PyTorch model weights and open FastAPI request buffers in RAM during chat inference.",
     "Keep large datasets streamed or batched so working memory does not spill onto slower disk swap.",
     "RAM trades persistence for speed compared with non-volatile SSD and HDD storage."),
    ("computing_os_net", "Solid State Drive",
     "A Solid State Drive (SSD) stores files persistently in NAND flash memory with no moving mechanical parts.",
     "Controllers map logical blocks to flash pages, use wear leveling, and read data rapidly over NVMe or SATA buses.",
     "Loading a 30 MB neural checkpoint and SQLite database within fractions of a second.",
     "Leave free disk space and avoid unnecessary unbuffered rewrites to extend flash endurance.",
     "SSDs offer dramatically lower seek latency and higher throughput than spinning hard disk drives."),
    ("computing_os_net", "Operating System Kernel",
     "The operating system kernel manages hardware resources, memory protection, process scheduling, and device drivers safely.",
     "User programs invoke system calls when they need file access, network sockets, or new memory allocations.",
     "Enforcing byte-range file locks via Windows msvcrt or Linux fcntl across concurrent Python processes.",
     "Handle OS-specific differences carefully in cross-platform file and path utilities.",
     "Kernel space runs privileged hardware control, while user space runs applications in isolated address spaces."),
    ("computing_os_net", "Process and Thread",
     "A process is an isolated running program with its own memory space, whereas threads are execution paths sharing one process memory.",
     "Processes communicate via IPC, files, or sockets; threads share variables and coordinate via locks or queues.",
     "A web server running worker processes while handling concurrent requests across lock-protected threads.",
     "Combine thread locks with OS file locks when multiple processes update the same JSON file.",
     "Processes trade slightly higher startup cost for crash and memory isolation compared with threads."),
    ("computing_os_net", "Virtual Memory",
     "Virtual memory gives each process a private contiguous address space mapped by hardware page tables to physical RAM or swap.",
     "The memory management unit translates virtual addresses and triggers page faults when data must load from disk.",
     "Preventing one crashed desktop app from corrupting another application's variables.",
     "Excessive paging to disk severely slows neural inference and interactive responsiveness.",
     "Virtual address isolation improves security and stability compared with direct physical addressing."),
    ("computing_os_net", "File System and Atomic Writes",
     "A file system organizes bytes on storage into directories, metadata, and files with atomic rename primitives.",
     "Atomic writes flush new bytes to a sibling temporary file and replace the target path in one step.",
     "Saving memory JSON safely so a sudden crash mid-write never leaves half-written corrupt JSON.",
     "Always flush and fsync the temporary file inside the same parent directory before os.replace.",
     "Atomic write-and-replace prevents truncation corruption compared with direct in-place open-write."),
    ("computing_os_net", "Domain Name System",
     "The Domain Name System (DNS) translates human-readable hostnames like localhost or domain names into IP addresses.",
     "Resolvers check local caches and hosts entries before querying hierarchical authoritative name servers.",
     "Resolving a local server address quickly without hardcoding raw IPv4 numbers everywhere.",
     "Cache DNS lookups carefully and remember stale entries can point to retired servers.",
     "DNS works like a distributed directory, whereas HTTP transfers application documents once connected."),
    ("computing_os_net", "HTTP and HTTPS",
     "HTTP is a stateless request-response protocol for web communication, and HTTPS wraps HTTP inside TLS encryption.",
     "Clients send methods like GET or POST with headers and bodies, receiving status codes such as 200, 401, or 404.",
     "A browser calling POST /api/execute and receiving JSON responses over a local loopback port.",
     "Validate response status codes and schemas on both client and server sides.",
     "HTTPS protects confidentiality and server authenticity against eavesdropping, unlike plaintext HTTP."),
    ("computing_os_net", "TCP and UDP",
     "TCP provides reliable ordered byte streams with acknowledgments, while UDP sends lightweight connectionless datagrams.",
     "TCP handles handshakes, congestion control, and retransmissions; UDP delivers low-overhead packets without delivery guarantees.",
     "Serving web pages and database traffic over TCP while streaming real-time audio packets over UDP.",
     "Choose TCP whenever missing or reordered packets would break data integrity.",
     "TCP prioritizes correctness and order, whereas UDP prioritizes minimal latency."),
    ("computing_os_net", "REST API Design",
     "A REST API models application capabilities as resources accessed via predictable URLs and standard HTTP verbs.",
     "Clear status codes, strict Pydantic payload validation, and consistent JSON schemas simplify client integration.",
     "Exposing GET /api/conversations/{id} and returning 404 when not owned or absent.",
     "Reject unknown fields or invalid enum values cleanly with HTTP 422 validation errors.",
     "Well-structured REST endpoints keep frontend and backend decoupled compared with ad-hoc RPC URLs."),
    ("computing_os_net", "Server-Sent Events",
     "Server-Sent Events (SSE) stream live incremental updates from server to browser over a single persistent HTTP response.",
     "The server formats each event with newline delimiters while the browser EventSource reconnects automatically on drop.",
     "Streaming real-time task execution progress milestones to the React workspace.",
     "Scope SSE streams strictly to authenticated session owners so progress events never leak across users.",
     "SSE fits unidirectional server-to-client updates more simply than bidirectional WebSockets."),

    # --- Software Engineering, Coding & Debugging ---
    ("programming_engineering", "Python Programming",
     "Python is a readable, dynamically typed general-purpose language widely used for automation, backend APIs, and machine learning.",
     "Code compiles to bytecode executed by the CPython VM, supported by rich standard libraries and native extensions like PyTorch.",
     "Writing a clean file-locked JSON manager or FastAPI service in under two hundred lines.",
     "Use explicit type checks where bool is a subclass of int in Python to avoid subtle bugs.",
     "Python prioritizes developer clarity and library ecosystem over raw compiled loop speed."),
    ("programming_engineering", "JavaScript and React",
     "JavaScript runs interactive logic in browsers, and React builds composable user interfaces driven by declarative component state.",
     "Components derive UI from props and state hooks, re-rendering efficiently when state transitions occur.",
     "Rendering a workbench panel that refreshes approval lists cleanly after an owner clicks Approve.",
     "Keep derived state computed during render rather than duplicating state in extra effect hooks.",
     "Declarative React components simplify state synchronization compared with manual imperative DOM edits."),
    ("programming_engineering", "SQLite Relational Database",
     "SQLite is an embedded transactional SQL database stored inside a single cross-platform file with zero external server process.",
     "ACID transactions, foreign keys, indexes, and parameterized queries ensure consistent persistence across restarts.",
     "Storing verified user accounts, conversation histories, and single-use approval records safely.",
     "Always enable foreign_keys pragma per connection and use ? placeholders to prevent SQL injection.",
     "SQLite fits local-first single-node apps cleanly compared with managing external database daemons."),
    ("programming_engineering", "Hash Maps and Dictionaries",
     "A hash map stores key-value pairs using a hash function for average constant-time lookup, insertion, and deletion.",
     "Keys map to internal bucket slots, resolving collisions cleanly while preserving insertion order in modern Python.",
     "Counting token pair frequencies during byte-pair encoding training across thousands of words.",
     "Only use immutable hashable objects as dictionary keys.",
     "Hash maps enable O(1) average lookup compared with O(n) linear list scanning."),
    ("programming_engineering", "Algorithm Complexity",
     "Algorithm complexity (Big-O notation) describes how runtime or memory grows as input size increases.",
     "Inspecting nested loops, sorting, and recursion depth predicts performance before deploying on large data.",
     "Replacing O(n^2) repeated list membership checks with an O(1) set lookup.",
     "Measure realistic workloads before optimizing micro-operations that rarely run.",
     "Lower asymptotic complexity scales smoothly on large inputs even on modest CPU hardware."),
    ("programming_engineering", "Unit Testing and Isolation",
     "Unit testing verifies individual functions and edge cases deterministically using temporary directories and controlled test doubles.",
     "Each test sets up clean state, exercises one contract, asserts exact outcomes, and tears down without side effects.",
     "Testing backup tampering detection inside TemporaryDirectory without touching production user data.",
     "Never let automated tests write directly into production databases or memory files.",
     "Isolated fast unit tests catch regressions immediately, whereas unmocked manual checks skip edge cases."),
    ("programming_engineering", "Debugging Methodology",
     "Debugging systematically reproduces a failure, isolates variables, identifies root cause, verifies a minimal fix, and adds a regression test.",
     "Reading tracebacks, checking inputs and state transitions, and testing hypotheses replaces random guessing.",
     "Spotting that a Windows permission error during file locking stemmed from reading byte 0 before locking.",
     "Verify both the failing case and neighboring happy paths after applying a fix.",
     "Root-cause fixes permanently remove defects, unlike suppressing error messages."),
    ("programming_engineering", "Git Version Control",
     "Git tracks file revisions as immutable commits across branches, enabling diff review, safe branching, and clean rollbacks.",
     "Working changes stage into the index and commit as content-addressed snapshots linked to parent history.",
     "Reviewing git diff before committing ensures temporary scratch scripts never enter production commits.",
     "Keep commits cohesive and avoid committing secrets, binaries, or unreviewed temporary logs.",
     "Structured version history beats ad-hoc duplicate .bak files scattered across folders."),
    ("programming_engineering", "Refactoring and Code Reuse",
     "Refactoring improves code structure, readability, and shared helper reuse without changing external behavior.",
     "Extracting repeated validation or lock wrappers into one tested helper removes copy-paste drift.",
     "Unifying identical engine protection checks into one shared orchestrator module.",
     "Run the full test suite before and after every refactor step.",
     "Clean modular helpers cut bug surface area compared with duplicated multi-copy logic."),
    ("programming_engineering", "Exception Handling and Fail-Closed Design",
     "Fail-closed exception handling catches anticipated operational failures explicitly while denying unsafe access by default.",
     "Narrow except blocks preserve stack clarity, clean up resources in finally blocks, and never swallow security errors silently.",
     "Returning empty recall results if owner_id is invalid instead of leaking fallback records.",
     "Avoid bare except blocks that hide syntax errors, permission violations, or corruption.",
     "Explicit validation + narrow recovery handles outages gracefully without compromising authorization."),

    # --- Artificial Intelligence, LLMs & Data Science ---
    ("ai_ml_data", "Transformer Language Model",
     "A Transformer is a neural network architecture that models relationships across every token in parallel using self-attention.",
     "Embeddings enter stacked attention and feed-forward blocks that predict next-token probability distributions.",
     "StarVLLM generates replies token by token from prompt context using causal self-attention.",
     "Causal masking prevents training tokens from peeking at future answer tokens.",
     "Transformers parallelize sequence training far better than sequential recurrent networks."),
    ("ai_ml_data", "Rotary Position Embeddings",
     "Rotary Position Embeddings (RoPE) inject token order by rotating query and key vectors according to sequence index.",
     "Cosine and sine frequency pairs encode relative distance naturally inside dot-product attention scores.",
     "Helping causal attention distinguish earlier context turns from the latest user question.",
     "Ensure attention head dimension is even so rotary pairs align cleanly.",
     "RoPE models relative positions cleanly without adding separate learned absolute position tables."),
    ("ai_ml_data", "RMSNorm Normalization",
     "RMSNorm stabilizes deep neural network activations by scaling vectors by their root mean square amplitude.",
     "Pre-norm residual blocks normalize inputs before attention and FFN layers so gradients stay well-scaled.",
     "Preventing exploding activations across stacked transformer decoder blocks during training.",
     "Include a small epsilon like 1e-6 to avoid division by zero on padded or zeroed states.",
     "RMSNorm achieves comparable stability to LayerNorm with fewer operations by omitting mean centering."),
    ("ai_ml_data", "SwiGLU Feed-Forward Network",
     "SwiGLU is a gated feed-forward block combining SiLU activation on one linear projection with a multiplicative value gate.",
     "Three weight matrices project hidden states up cleanly, gate informative features, and project back down.",
     "Transforming contextualized attention representations inside every StarVLLM decoder layer.",
     "Balance FFN hidden width against CPU RAM and latency budgets.",
     "Gated SwiGLU typically yields stronger language modeling accuracy than plain ReLU MLPs."),
    ("ai_ml_data", "Grouped-Query Attention",
     "Grouped-Query Attention (GQA) shares fewer key-value heads across groups of query heads to reduce memory overhead.",
     "Each KV head repeats cleanly across matching query heads during scaled dot-product attention.",
     "Using 4 or 6 query heads paired with 2 KV heads inside StarVLLM.",
     "Ensure num_heads is evenly divisible by num_kv_heads.",
     "GQA balances fast compact KV representation against the expressiveness of full multi-head attention."),
    ("ai_ml_data", "Byte-Pair Encoding Tokenizer",
     "Byte-Pair Encoding (BPE) builds a subword vocabulary by iteratively merging the most frequent adjacent symbol pairs.",
     "Byte-level BPE starts from 256 UTF-8 byte tokens so arbitrary punctuation, code, or rare words never become UNK.",
     "Tokenizing Python code, mixed punctuation, and English conversation losslessly into subword IDs.",
     "Keep special tokens like BOS, EOS, USER, and ASSISTANT explicitly protected from merging.",
     "Larger subword vocabularies shorten sequence lengths compared with character or tiny byte vocabularies."),
    ("ai_ml_data", "Loss Masking in Chat Training",
     "Loss masking computes cross-entropy loss only on assistant response tokens while ignoring prompt and padding tokens.",
     "A boolean mask zeros out gradients on user prompt prefixes so the model learns to answer rather than echo questions.",
     "Training StarVLLM only on tokens following the ASSISTANT marker up to EOS.",
     "Verify every training pair retains at least one unmasked target token after sequence truncation.",
     "Prompt-masked SFT produces cleaner chat replies than unmasked next-token training."),
    ("ai_ml_data", "Overfitting vs Generalization",
     "Overfitting occurs when a model memorizes training examples without performing accurately on unseen prompts.",
     "Tracking a strictly disjoint held-out validation split detects when validation loss stops improving.",
     "Holding back 7 percent of domain and conversational pairs to verify real generalization after training.",
     "Never mix evaluation benchmark sentences into training files.",
     "Low held-out validation perplexity proves real learning, whereas low training loss alone may only reflect memorization."),
    ("ai_ml_data", "Retrieval-Augmented Generation",
     "Retrieval-Augmented Generation (RAG) grounds model answers by fetching verified facts and scoped memories before generation.",
     "A retriever selects top matching documents or graph relationships, enforcing owner ACLs before building context.",
     "Answering StarV questions from curated knowledge.json plus owner-permitted memory.",
     "Enforce access permissions inside retrieval before ever formatting retrieved text into prompts.",
     "RAG keeps factual answers current and auditable without needing expensive weight retraining."),
    ("ai_ml_data", "Decoding and Repetition Penalty",
     "Decoding selects output tokens from model logits using greedy argmax, temperature scaling, top-k filtering, and repetition penalties.",
     "Repetition penalties dampen scores of recently generated tokens to prevent looping phrases.",
     "Generating concise greedy answers at temperature 0.0 with repetition_penalty 1.12 in CPU chat.",
     "Stop generation immediately on EOS, BOS, PAD, or USER role tokens.",
     "Greedy decoding maximizes deterministic consistency, while controlled top-k sampling adds variety."),

    # --- Security, Privacy & Systems Safety ---
    ("security_privacy", "Principle of Least Privilege",
     "Least privilege restricts every user, agent, and process to only the permissions required for its current authorized task.",
     "Default settings deny risky actions such as shell commands, network research, or cross-owner memory access until approved.",
     "Requiring explicit Web Research enablement before PersonalAI contacts online evidence collectors.",
     "Never escalate agent permissions implicitly during fallback error paths.",
     "Default-deny boundaries limit blast radius compared with permissive wildcard trust."),
    ("security_privacy", "SHA256 Integrity Verification",
     "SHA256 computes a deterministic 256-bit cryptographic digest that changes drastically if even a single byte changes.",
     "Systems store expected hex hashes before edits and verify digests with constant-time comparison afterward.",
     "Binding change-set approvals and backup manifests to exact SHA256 fingerprints in StarV.",
     "Always use hmac.compare_digest when comparing sensitive hashes or signatures.",
     "Cryptographic hashes detect tampering reliably, unlike simple file-size or timestamp checks."),
    ("security_privacy", "Authentication and Session Security",
     "Authentication verifies who a user is via trusted identity providers, while signed sessions bind follow-up API requests to that user.",
     "Session middleware stores verified user IDs in HTTP-only cookies and rejects unauthenticated protected calls with 401.",
     "Scoping SQLite conversations and approvals strictly to authenticated_user_id(request).",
     "Clear prior session state cleanly during login and logout transitions.",
     "Session authentication prevents horizontal impersonation compared with trusting client-supplied user IDs."),
    ("security_privacy", "Symbolic Link Traversal Defense",
     "Symlink traversal checks inspect each path segment via lstat and verify resolved paths stay strictly inside the allowed workspace root.",
     "Using O_NOFOLLOW and comparing pre/post file descriptors prevents redirecting reads or backups to sensitive files.",
     "Rejecting symlinks inside ChangeSetManager and SelfDevelopmentBackupManager before creating backups.",
     "Validate canonical relative paths before joining or opening files.",
     "Segment-by-segment symlink rejection protects system files better than naive string path prefix checks."),
    ("security_privacy", "Privacy Boundaries Across Identities",
     "Identity isolation guarantees one authenticated owner cannot view, classify, approve, or consent on another owner's data.",
     "Database queries filter by user_id, and memory recall rejects missing, legacy unowned, or mismatched owner records.",
     "Blocking User 2 from viewing User 1's Personal Memory or self-development change-set approvals.",
     "Test negative cross-user access paths explicitly in every security regression suite.",
     "Strict owner-scoped storage guarantees privacy even inside shared multi-user installations."),

    # --- Mathematics, Logic, Physics & Chemistry ---
    ("math_physics_chem", "Percentages and Ratios",
     "A percentage expresses a ratio as parts per hundred, making comparisons across different totals straightforward.",
     "Divide the part by the whole and multiply by 100 to obtain percentage; reverse by multiplying total by percent divided by 100.",
     "Scoring 18 out of 20 benchmark items equals 90 percent.",
     "Check whether a percentage change refers to percentage points or relative fractional change.",
     "Normalized percentages make datasets of unequal size comparable unlike raw counts alone."),
    ("math_physics_chem", "Linear Equations and Algebra",
     "A linear equation relates variables using first-power terms and constants that graph as a straight line.",
     "Applying inverse operations equally to both sides isolates the unknown variable cleanly.",
     "Solving 3x + 6 = 21 gives 3x = 15 and x = 5.",
     "Substitute your solved number back into the original equation to confirm equality.",
     "Linear relationships maintain constant slope everywhere, unlike quadratic or exponential curves."),
    ("math_physics_chem", "Probability and Statistics",
     "Probability quantifies how likely an event is between 0 and 1, while statistics summarizes patterns across observed samples.",
     "Mean averages values, median finds the midpoint unaffected by extreme outliers, and variance measures spread.",
     "Calculating held-out classification accuracy and mean cross-entropy across test records.",
     "Inspect both distribution spread and outliers before trusting an average alone.",
     "Median resists skewed spikes better than arithmetic mean in latency measurements."),
    ("math_physics_chem", "Mechanics: Force, Work, and Power",
     "In classical physics, force accelerates mass (F = m * a), work transfers energy over distance, and power measures rate of work.",
     "Energy measured in joules stays conserved across closed systems, transforming between kinetic, potential, and thermal forms.",
     "A 65-watt laptop processor running for one hour consumes 65 watt-hours, or 234,000 joules.",
     "Verify matching SI units—kilograms, meters, seconds, newtons, joules, and watts—before multiplying.",
     "Energy tracks total work capacity over time, whereas power measures instantaneous consumption rate."),
    ("math_physics_chem", "Electricity Basics: Voltage, Current, Resistance",
     "Voltage is electrical potential difference, current is charge flow rate, and resistance opposes current according to Ohm's law (V = I * R).",
     "Electric power equals voltage multiplied by current (P = V * I), determining heat dissipation and battery life.",
     "A 5-volt USB rail supplying 2 amperes delivers 10 watts of power.",
     "Check power limits carefully when sizing adapters, cables, and portable battery packs.",
     "Voltage acts like pressure pushing charge, whereas current measures how much charge flows per second."),
    ("math_physics_chem", "Atoms, Molecules, and Chemical Bonds",
     "Atoms consist of protons, neutrons, and electrons that join via ionic or covalent bonds to form stable molecules.",
     "Covalent bonds share electron pairs between atoms, while ionic bonds transfer electrons creating electrostatic attraction.",
     "Two hydrogen atoms sharing electrons with one oxygen atom form a water molecule (H2O).",
     "Balance atom counts on both sides of a chemical reaction equation.",
     "Covalent sharing builds discrete molecular structures, whereas ionic salts form repeating crystal lattices."),
    ("math_physics_chem", "Acids, Bases, and pH Scale",
     "The pH scale measures hydrogen ion concentration from 0 to 14, with values below 7 acidic, 7 neutral, and above 7 basic.",
     "Because pH is logarithmic, each whole-number step represents a tenfold change in acidity.",
     "Lemon juice sits near pH 2, pure water at pH 7, and baking soda solution around pH 8 to 9.",
     "Always wear protective gear and dilute concentrated acids slowly into water, never water into acid.",
     "Neutralization reactions combine acids and bases to form water and salt."),

    # --- Biology, Earth, Environment & Geography ---
    ("science_earth_life", "Cells, DNA, and Proteins",
     "Cells are the fundamental structural units of life, storing genetic instructions in DNA that direct protein synthesis.",
     "Genes transcribe DNA into messenger RNA, which ribosomes translate into folded amino-acid chains performing cellular tasks.",
     "Enzymes built from proteins speed up digestion and cellular energy metabolism.",
     "Small mutations in DNA sequences can alter protein shape and biological function.",
     "DNA stores long-term hereditary code safely, while mRNA carries short-lived working instructions."),
    ("science_earth_life", "Photosynthesis and Cellular Respiration",
     "Photosynthesis converts sunlight, carbon dioxide, and water into glucose and oxygen, while respiration releases that chemical energy.",
     "Chloroplasts capture light energy in plants; mitochondria break glucose down with oxygen into ATP energy molecules.",
     "Green leaves producing oxygen during daylight while plants and animals consume ATP continuously.",
     "Remember light intensity, water, and temperature all limit photosynthetic efficiency.",
     "Photosynthesis stores solar energy into bonds, whereas cellular respiration unlocks it for cellular work."),
    ("science_earth_life", "Water Cycle and Climate",
     "The water cycle circulates Earth's water continuously through evaporation, condensation, precipitation, and runoff driven by solar heat.",
     "Water vapor rises, cools into clouds, falls as rain or snow, replenishes aquifers, and returns toward oceans.",
     "Data center evaporative cooling consumes freshwater drawn from regional watersheds monitored by sustainability tools.",
     "Distinguish short-term daily weather forecasts from multi-decade climate patterns.",
     "Freshwater represents a small accessible fraction of global water despite oceans covering most of Earth."),
    ("science_earth_life", "Renewable vs Fossil Energy",
     "Renewable energy harnesses regenerating sources such as solar, wind, and hydro, whereas fossil fuels burn ancient carbon deposits.",
     "Photovoltaic cells convert sunlight directly into DC electricity, while turbines generate AC power from wind or falling water.",
     "Running local inference during high-solar grid hours lowers carbon intensity per kilowatt-hour.",
     "Combine renewable generation with storage or flexible compute scheduling to handle intermittency.",
     "Renewables emit zero fuel-combustion carbon at operation time, unlike coal or natural gas."),
    ("science_earth_life", "Geography and Time Zones",
     "Geography studies Earth's continents, oceans, climates, and human settlements, while 24 standard time zones align clocks with solar longitude.",
     "UTC serves as the universal reference clock; storing timestamps in UTC avoids daylight-saving ambiguity in software.",
     "Converting UTC database timestamps cleanly into the user's local +05:30 clock only when displaying UI views.",
     "Always persist timezone-aware ISO timestamps in APIs, logs, and memory expiry records.",
     "Coordinated Universal Time stays invariant worldwide, unlike regional local clock offsets."),

    # --- Everyday Productivity, Finance & Practical Skills ---
    ("everyday_skills_productivity", "Task Prioritization",
     "Task prioritization ranks work by real impact, urgency, and dependencies so important long-term goals never get buried by noise.",
     "Grouping work into must-do blockers, scheduled important tasks, and deferrable items creates calm focus.",
     "Fixing a broken concurrency lock before adding cosmetic features keeps systems stable.",
     "Revisit your priority list whenever new urgent constraints arrive rather than keeping stale plans.",
     "Working on high-leverage tasks beats staying busy on low-impact chores."),
    ("everyday_skills_productivity", "Personal Budgeting Basics",
     "A personal budget tracks expected income against fixed bills, variable essentials, savings goals, and discretionary spending.",
     "Automating emergency savings first and categorizing recurring subscriptions prevents silent budget drift.",
     "Setting aside monthly reserves before planning optional hardware upgrades.",
     "Track actual spending for thirty days so budget estimates reflect reality rather than guesses.",
     "Zero-based allocation assigns every unit of income a clear purpose compared with loose mental tracking."),
    ("everyday_skills_productivity", "Compound Interest",
     "Compound interest calculates returns not only on the initial principal but also on previously accumulated interest over time.",
     "Because growth scales exponentially with rate and duration, starting consistently early amplifies long-term savings.",
     "Regular monthly savings compounding steadily over ten years outpaces larger late lump sums.",
     "Watch compound interest work against you on high-APR revolving credit balances.",
     "Simple interest grows linearly from principal alone, whereas compound growth accelerates over periods."),
    ("everyday_skills_productivity", "Technical Writing and Documentation",
     "Clear technical documentation helps future readers understand architecture, exact commands, constraints, and recovery procedures rapidly.",
     "Lead with purpose and high-level structure, use exact file paths and examples, and document non-obvious caveats.",
     "Recording SHA256 baselines, rollback steps, and exact pytest verification commands after a release.",
     "Keep docs close to actual behavior and remove stale claims after refactoring.",
     "Concise actionable runbooks save debugging hours compared with walls of outdated prose."),
    ("everyday_skills_productivity", "Troubleshooting Checklist",
     "A troubleshooting checklist isolates faults quickly by verifying basics—power, inputs, logs, permissions, and recent changes—in order.",
     "Testing one assumption at a time prevents introducing second bugs while investigating the first.",
     "Checking authentication status, API endpoint path, and error logs when a frontend button reports 401.",
     "Capture the exact error message before restarting or clearing logs.",
     "Ordered elimination finds causes faster than random configuration edits."),
]


# Secondary everyday topics & practical Q&A templates (~100 concise varied topics)
EXTENDED_EVERYDAY_TOPICS = [
    ("everyday_skills_productivity", "Time Blocking", "scheduling dedicated calendar blocks for single focused tasks instead of constant multitasking"),
    ("everyday_skills_productivity", "Note Taking", "capturing key concepts, questions, and decisions concisely in searchable structured notes"),
    ("everyday_skills_productivity", "Goal Setting", "turning broad ambitions into concrete milestones with measurable acceptance criteria and realistic deadlines"),
    ("everyday_skills_productivity", "Decision Journal", "recording why an important choice was made, expected outcomes, and later lessons learned"),
    ("everyday_skills_productivity", "Deep Work", "working without notifications or context switching on cognitively demanding tasks"),
    ("everyday_skills_productivity", "Spaced Repetition", "reviewing concepts at expanding intervals to strengthen long-term memory recall"),
    ("everyday_skills_productivity", "Pomodoro Technique", "alternating focused twenty-five-minute work intervals with short five-minute recovery breaks"),
    ("everyday_skills_productivity", "Meeting Hygiene", "sharing a written agenda beforehand, sticking to decisions, and closing with clear owners"),
    ("everyday_skills_productivity", "Emergency Fund", "keeping accessible cash savings covering three to six months of essential living expenses"),
    ("everyday_skills_productivity", "Digital Organization", "naming files consistently with dates and topics and archiving completed projects cleanly"),
    ("computing_os_net", "Command Line Interface", "interacting with operating systems and scripts directly through typed commands and pipelines"),
    ("computing_os_net", "Environment Variables", "passing configuration secrets and runtime flags cleanly without hardcoding them inside source files"),
    ("computing_os_net", "JSON Data Format", "human-readable lightweight key-value and array text syntax used across APIs and config files"),
    ("computing_os_net", "JSONL Streaming Format", "storing one independent JSON object per line so huge datasets can stream line by line"),
    ("computing_os_net", "Caching Strategy", "storing recently computed or fetched responses temporarily to reduce latency and repeated work"),
    ("computing_os_net", "Load Balancing", "distributing incoming client requests across multiple healthy workers so no single instance overloads"),
    ("computing_os_net", "Reverse Proxy", "forwarding client web traffic securely to backend application servers while enforcing headers and TLS"),
    ("computing_os_net", "Port Numbers", "numeric transport endpoints identifying distinct local network services such as HTTP web servers"),
    ("computing_os_net", "Localhost Loopback", "internal 127.0.0.1 network interface keeping client-to-server traffic strictly inside the local machine"),
    ("computing_os_net", "Unicode and UTF-8", "universal text encoding supporting characters across languages and symbols losslessly across platforms"),
    ("programming_engineering", "Object-Oriented Programming", "organizing code around classes that pair data state with methods enforcing clear invariants"),
    ("programming_engineering", "Functional Purity", "writing deterministic functions that return outputs solely from inputs without hidden external mutations"),
    ("programming_engineering", "Dependency Injection", "passing dependencies like test directories or mock stores into classes rather than hardcoding globals"),
    ("programming_engineering", "Schema Migration", "updating database tables or JSON schemas carefully so existing stored records remain valid without loss"),
    ("programming_engineering", "Idempotency", "designing operations so accidental duplicate calls produce the same safe final state without corruption"),
    ("programming_engineering", "Concurrency Safety", "protecting shared files and memory with locks so parallel threads or processes never race"),
    ("programming_engineering", "Code Review", "reading diffs carefully for correctness, security, edge cases, clarity, and test coverage before merging"),
    ("programming_engineering", "Input Validation", "checking types, ranges, null bytes, and permissions at API boundaries before acting on inputs"),
    ("programming_engineering", "Regression Testing", "keeping automated tests for past bug fixes so repaired issues never silently return later"),
    ("programming_engineering", "Mocking in Tests", "substituting controlled test doubles for slow or external services to verify logic deterministically"),
    ("ai_ml_data", "Vocabulary Size Trade-off", "balancing compact embedding memory and CPU speed against shorter subword token sequences"),
    ("ai_ml_data", "Context Window", "maximum number of prompt plus generated tokens a Transformer model processes in one forward pass"),
    ("ai_ml_data", "Weight Tying", "sharing one matrix between token input embeddings and output vocabulary logits to save parameters"),
    ("ai_ml_data", "Cosine Learning Rate Decay", "warming or tapering optimizer step sizes smoothly toward a low minimum for steady convergence"),
    ("ai_ml_data", "Gradient Clipping", "capping gradient vector norms before optimizer updates to prevent sudden unstable loss spikes"),
    ("ai_ml_data", "AdamW Optimizer", "adaptive momentum gradient optimizer applying decoupled weight decay regularization cleanly"),
    ("ai_ml_data", "Embedding Space", "continuous vector geometry where semantically related words or concepts sit closer together"),
    ("ai_ml_data", "Semantic Similarity", "comparing meaning overlap between sentences beyond literal word-for-word string matching"),
    ("ai_ml_data", "Knowledge Graph", "structured network of concept nodes and typed relationships supporting connected reasoning"),
    ("ai_ml_data", "Temperature Sampling", "scaling logits before sampling to choose between deterministic precision and creative variation"),
    ("security_privacy", "Audit Logging", "recording append-only timestamped security events such as approvals, consent changes, and rollbacks"),
    ("security_privacy", "Fail-Closed Authorization", "denying access automatically whenever identity, tokens, or ACL metadata are missing or malformed"),
    ("security_privacy", "Role and Owner Scoping", "ensuring every query filters records strictly against verified authenticated ownership"),
    ("security_privacy", "Cross-Site Session Cookies", "binding cookie scope with SameSite flags and session clearing to block session hijacking"),
    ("security_privacy", "Constant-Time Comparison", "comparing secret digests in fixed time so attackers cannot infer matching bytes via timing"),
    ("security_privacy", "Path Canonicalization", "normalizing slashes and resolving symlinks to reject directory traversal attempts like dot-dot segments"),
    ("security_privacy", "Passwordless OAuth Login", "delegating password checks to trusted identity providers returning signed verified subject tokens"),
    ("security_privacy", "Data Minimization", "storing only necessary fields and keeping temporary artifacts temporary with explicit TTL expiry"),
    ("math_physics_chem", "Fractions and Decimals", "representing parts of a whole accurately and converting cleanly between ratios and base-ten forms"),
    ("math_physics_chem", "Pythagorean Theorem", "relating right-triangle leg squares to the hypotenuse squared in Euclidean geometry"),
    ("math_physics_chem", "Prime Numbers", "integers greater than 1 divisible only by 1 and themselves, forming building blocks of factorization"),
    ("math_physics_chem", "Logarithms", "inverse exponent functions compressing wide multiplicative scales such as decibels and pH cleanly"),
    ("math_physics_chem", "Thermodynamics First Law", "energy conservation rule stating total internal energy change equals heat added minus work done"),
    ("math_physics_chem", "Thermodynamics Second Law", "entropy principle explaining why heat flows spontaneously from warmer bodies to cooler ones"),
    ("math_physics_chem", "Gravity and Orbits", "mutual attraction proportional to mass that keeps planets orbiting stars and satellites circling Earth"),
    ("math_physics_chem", "States of Matter", "solid, liquid, gas, and plasma phases determined by particle thermal kinetic energy and bonding"),
    ("math_physics_chem", "Chemical Reaction Equilibrium", "dynamic state where forward and reverse reaction rates balance at constant concentrations"),
    ("science_earth_life", "Homeostasis", "physiological self-regulation keeping body temperature, fluids, and blood chemistry within healthy limits"),
    ("science_earth_life", "Immune System Basics", "coordinated cellular and antibody defenses identifying and neutralizing unfamiliar pathogens"),
    ("science_earth_life", "Nutrition Fundamentals", "balancing proteins, complex carbohydrates, healthy fats, fiber, vitamins, minerals, and hydration"),
    ("science_earth_life", "Sleep and Memory Consolidation", "restorative brain cycles during which short-term experiences stabilize into long-term neural patterns"),
    ("science_earth_life", "Ecosystem Food Webs", "interconnected producer, consumer, and decomposer relationships cycling energy and nutrients"),
    ("science_earth_life", "Plate Tectonics", "slow movement of Earth's lithospheric plates shaping mountains, trenches, volcanoes, and earthquakes"),
    ("science_earth_life", "Greenhouse Effect", "atmospheric gases trapping outgoing infrared heat to keep planetary surface temperatures habitable"),
    ("science_earth_life", "Biodiversity", "variety of genes, species, and ecosystems strengthening natural resilience against environmental shocks"),
    ("starv_architecture", "Android Device Controller", "permission-checked ADB device pairing and approved mobile task orchestration in StarV"),
    ("starv_architecture", "Voice AI Interface", "local conversational frontend view connecting voice interaction smoothly to StarV chat routing"),
    ("starv_architecture", "Conversation Persistence", "SQLite-backed owner-scoped and agent-scoped thread storage supporting reload continuity"),
    ("starv_architecture", "Orchestrator Routing", "separating conversational questions cleanly from plan-approve-execute tool commands"),
    ("conversation_daily", "Everyday Courtesy", "using clear polite phrases like please, thank you, excuse me, and clear goodbyes in daily chat"),
    ("conversation_daily", "Giving Directions", "guiding someone smoothly using simple landmarks, left-or-right turns, distances, and verification points"),
    ("conversation_daily", "Planning Meals", "organizing balanced breakfasts, lunches, and dinners around seasonal produce and simple cooking times"),
    ("conversation_daily", "Grocery List Preparation", "grouping needed household items by aisle and checking pantry staples beforehand to avoid waste"),
    ("conversation_daily", "Packing for Trips", "listing clothing by weather forecast, chargers, documents, medicines, and small emergency essentials"),
    ("conversation_daily", "Reading Body Language", "noticing posture, tone, eye contact, and pauses carefully alongside spoken words in conversation"),
    ("conversation_daily", "Apologizing Sincerely", "owning a mistake clearly without shifting blame, acknowledging impact, and explaining corrective action"),
    ("conversation_daily", "Hosting Guests", "making visitors comfortable with clear directions, refreshments, tidy shared spaces, and warm conversation"),
    ("everyday_skills_productivity", "Kitchen Safety", "keeping knife blades sharp and dry, turning pot handles inward, and checking food storage temperatures"),
    ("everyday_skills_productivity", "Home Maintenance", "testing smoke alarms monthly, clearing vents, checking leaks early, and keeping shutoff valves labeled"),
    ("everyday_skills_productivity", "Comparing Unit Prices", "dividing total package price by weight or count so bulk discounts and true value stay clear"),
    ("everyday_skills_productivity", "Warranty and Receipts", "saving digital proof of purchase with model serial numbers cleanly in case warranty repair is needed"),
    ("everyday_skills_productivity", "Digital Password Hygiene", "using unique long passphrases per account inside an encrypted password vault with two-factor checks"),
    ("everyday_skills_productivity", "Checking Weather Forecasts", "comparing temperature ranges, precipitation probability, wind speed, and humidity before outdoor plans"),
    ("science_earth_life", "Photosynthesis Carbon Sink", "forests and oceans absorbing atmospheric carbon dioxide while releasing breathable oxygen"),
    ("science_earth_life", "Soil Conservation", "protecting topsoil nutrients and moisture using cover crops, composting, and reduced erosion"),
    ("science_earth_life", "Pollination", "transfer of pollen between flowers by bees, wind, and wildlife sustaining crops and ecosystems"),
    ("science_earth_life", "Antibiotic Stewardship", "completing prescribed bacterial treatments properly and never using antibiotics for viral colds"),
    ("science_earth_life", "Solar System Scale", "understanding rocky inner planets, gas giants, asteroids, and vast astronomical light distances"),
    ("science_earth_life", "Tides and Moon Phases", "gravitational pull of the Moon and Sun raising predictable coastal high and low ocean tides"),
    ("math_physics_chem", "Area and Volume", "calculating flat two-dimensional surface coverage versus three-dimensional container capacity cleanly"),
    ("math_physics_chem", "Unit Conversion", "multiplying cleanly by conversion factors like 1000 meters per kilometer or 60 minutes per hour"),
    ("math_physics_chem", "Sound Waves", "mechanical pressure vibrations traveling through air, water, and solids measured in hertz and decibels"),
    ("math_physics_chem", "Light Refraction", "bending of light rays when passing between air, water, or glass lenses at different speeds"),
    ("math_physics_chem", "States of Water Calibration", "freezing at 0 degrees Celsius and boiling near 100 degrees Celsius at standard sea-level pressure"),
    ("ai_ml_data", "Benchmark Hygiene", "maintaining strict isolation between evaluation test prompts and model training datasets"),
    ("ai_ml_data", "Prompt Formatting", "wrapping system, user, and assistant tags cleanly so causal generation stops accurately at boundaries"),
    ("ai_ml_data", "Latency Profiling", "timing tokenization, model forward passes, and decoding steps per token to tune CPU responsiveness"),
    ("programming_engineering", "Graceful Shutdown", "flushing buffers, closing database connections, and releasing file locks cleanly before process exit"),
    ("programming_engineering", "Error Status Codes", "distinguishing 400 validation errors, 401 auth errors, 403 permission denials, 404 misses, and 409 conflicts"),
    ("computing_os_net", "File Permissions", "operating system read, write, and execute flags limiting which accounts may view or alter stored files"),
    ("computing_os_net", "Checksum Verification", "comparing computed file hashes before and after download or transfer to detect corruption early"),
    ("security_privacy", "Backup Retention", "keeping dated clean restore points outside active edit paths so accidental overwrites never destroy history"),
    ("security_privacy", "Consent Audit Trail", "preserving immutable timestamped records of who granted or revoked optional permissions and when"),
    ("conversation_daily", "Morning Small Talk", "greeting warmly, asking briefly how someone is doing, and wishing them a productive smooth day ahead"),
    ("conversation_daily", "Thanking Someone Thoughtfully", "naming the specific action or clear advice that helped you rather than giving only a rushed one-word reply"),
    ("conversation_daily", "Asking Follow-Up Questions", "building naturally on what the speaker just shared so conversation flows smoothly toward real understanding"),
    ("conversation_daily", "Expressing Uncertainty Honestly", "saying clearly what you know versus what needs checking instead of inventing confident-sounding guesses"),
    ("everyday_skills_productivity", "Reading Contracts Carefully", "checking renewal dates, fee tables, cancellation rules, and responsibilities calmly before signing agreements"),
    ("everyday_skills_productivity", "Maintaining Healthy Eyes", "following the twenty-twenty-twenty rule by looking twenty feet away every twenty minutes during screen work"),
    ("math_physics_chem", "Simple Probability", "dividing the number of favorable equally likely outcomes by the total number of possible outcomes cleanly"),
    ("math_physics_chem", "Angles and Triangles", "measuring rotation in degrees where three interior angles of a flat triangle always add up to 180 degrees"),
    ("science_earth_life", "Renewable Battery Storage", "storing surplus electricity chemically in batteries so clean energy stays ready after sunset or calm wind"),
    ("science_earth_life", "Freshwater Conservation", "fixing leaks promptly, mulching garden beds, and reusing safe graywater where practical to protect local supplies"),
    ("computing_os_net", "Command History and Logs", "recording structured timestamped command outputs cleanly so problems can be diagnosed after completion"),
    ("programming_engineering", "Graceful Error Messages", "explaining clearly what failed, why validation stopped it, and the exact safe step the user can take next"),
]


def _word_count(text):
    return len(str(text).split())


def _expand_concepts():
    pairs = []
    for domain, name, definition, mechanism, example, tip, comparison in CONCEPT_CATALOG:
        pairs.append((
            domain,
            f"What is {name}?",
            definition,
        ))
        pairs.append((
            domain,
            f"How does {name} work?",
            f"{mechanism} For example, {example[0].lower() + example[1:]}",
        ))
        pairs.append((
            domain,
            f"Give a practical example and tip for {name}.",
            f"Example: {example} Key tip: {tip}",
        ))
        pairs.append((
            domain,
            f"Why does {name} matter in practice?",
            f"{comparison} In practice, {tip[0].lower() + tip[1:]}",
        ))
        pairs.append((
            domain,
            f"[Previous context]\nUser: Tell me about {name}.\nAI: {definition}\n[End context]\nUser question: Explain that more simply.",
            f"In simple terms, {name} means: {definition} {tip}",
        ))

    for domain, topic, core_summary in EXTENDED_EVERYDAY_TOPICS:
        pairs.append((
            domain,
            f"What is {topic}?",
            f"{topic} is the practice of {core_summary}.",
        ))
        pairs.append((
            domain,
            f"How can I apply {topic} effectively?",
            f"Apply {topic} by focusing consistently on {core_summary}, starting with one clear small step and verifying outcomes.",
        ))
        pairs.append((
            domain,
            f"Explain {topic} briefly for normal conversation.",
            f"Simply put, {topic} helps you handle tasks cleanly through {core_summary}.",
        ))

    # Conversational scenario & utility variations across everyday tasks
    daily_topics = [
        ("planning a weekend study session", "pick two core topics, set clear forty-minute blocks, write quick self-test questions, and wrap up with a summary"),
        ("explaining a technical error to a non-technical teammate", "skip jargon, describe what stopped working, explain user impact in plain words, and state the fix timeline"),
        ("starting a brand-new coding project", "define one small working feature first, initialize a clean folder layout, add automated tests early, and back up baselines"),
        ("choosing between speed and reliability", "choose reliability first for data, security, and state changes, and optimize speed once correctness tests pass"),
        ("preparing for a busy morning", "review deadlines the evening before, group related messages, and protect the first hour for high-focus work"),
        ("handling conflicting feedback", "list the underlying concern behind each comment, measure concrete trade-offs, and test the cleanest middle path"),
        ("tracking daily learning progress", "log one new concept learned, one mistake corrected, and one concrete question for tomorrow"),
        ("organizing shared family schedules", "use one agreed calendar, confirm responsibilities clearly ahead of time, and send gentle reminders before deadlines"),
        ("writing concise status updates", "state what is completed, what is running next, any blockers needing a decision, and exact verified results"),
        ("keeping local files organized safely", "avoid duplicate untitled copies, separate raw inputs from generated outputs, and timestamp formal backups"),
    ]
    for topic, guidance in daily_topics:
        pairs.append((
            "conversation_daily",
            f"What is a good approach for {topic}?",
            f"A reliable approach for {topic} is to {guidance}.",
        ))
        pairs.append((
            "conversation_daily",
            f"Can you give me quick advice on {topic}?",
            f"To handle {topic} smoothly, {guidance}. Keep each step measurable so you always know what comes next.",
        ))

    # Practical conversational vocabulary & everyday Q&A scenarios across core daily domains
    practical_scenarios = [
        ("conversation_daily", "How do I ask someone to repeat something politely?",
         "Say, 'Could you please repeat that one more time? I want to make sure I understood correctly.'"),
        ("conversation_daily", "What should I say when I need more time on a task?",
         "Be upfront early: 'I am working through this carefully and want to verify the checks—can I send it by this afternoon?'"),
        ("conversation_daily", "How do I turn down an extra request kindly?",
         "Thank them for thinking of you, state your current priority commitments honestly, and suggest another timing or option if possible."),
        ("conversation_daily", "What is a helpful way to start a focused conversation?",
         "Share one sentence on the goal, one sentence on current context, and ask the exact decision you want feedback on."),
        ("conversation_daily", "How can I check if I understood instructions properly?",
         "Restate the goal, boundaries, and final deliverable in your own words and ask whether anything is missing."),
        ("conversation_daily", "Give me an example of clear everyday writing.",
         "Clear writing says 'Please review the updated budget sheet by 4 PM so we can finalize orders' rather than hiding the deadline at the bottom."),
        ("conversation_daily", "Why do small checklists reduce mistakes?",
         "Checklists offload routine memory steps from your head so nothing critical gets skipped when you feel tired or rushed."),
        ("conversation_daily", "What is the best response when someone helps you?",
         "Give a specific thank-you noting what helped, because specific gratitude reinforces clear teamwork."),
        ("conversation_daily", "How do you recover calmly after making a mistake?",
         "Acknowledge the error quickly without excuses, assess impact, restore known-good state, fix root cause, and confirm verification."),
        ("conversation_daily", "When should I ask a clarifying question instead of guessing?",
         "Ask immediately whenever a requirement is ambiguous and the wrong guess would waste time or modify important files."),
        ("conversation_daily", "How do you explain a big goal to a beginner?",
         "Start with why it matters in everyday life, introduce three building blocks, and walk through one tiny hands-on example."),
        ("conversation_daily", "What keeps a daily routine realistic?",
         "Allow buffer time between commitments instead of scheduling every single minute back-to-back."),
    ]
    pairs.extend(practical_scenarios)

    # Rich everyday Q&A glossary across all domains to guarantee broad usable vocabulary coverage (>= 52,000 words)
    usable_terms = [
        # Tech & Software
        ("computing_os_net", "Algorithm", "step-by-step finite set of rules for computing an output from valid inputs"),
        ("computing_os_net", "Compiler", "translator program that converts high-level source code into machine code prior to execution"),
        ("computing_os_net", "Interpreter", "runtime engine executing source instructions or bytecode line by line without full ahead-of-time linking"),
        ("computing_os_net", "Bandwidth", "maximum data transfer capacity of a network link measured in bits per second"),
        ("computing_os_net", "Throughput", "actual sustained volume of completed work or bytes transferred per unit of time"),
        ("computing_os_net", "Latency", "time elapsed between sending a request or signal and receiving its initial response"),
        ("computing_os_net", "Packet", "formatted unit of network data carrying headers for routing plus an application payload"),
        ("computing_os_net", "Router", "network device inspecting destination addresses to forward packets across connected subnets"),
        ("computing_os_net", "Firewall", "security boundary filtering inbound and outbound network traffic according to explicit rules"),
        ("computing_os_net", "Virtual Machine", "software-emulated computer running an isolated guest operating system on host hardware"),
        ("computing_os_net", "Container", "lightweight OS-level isolated runtime packaging code and dependencies cleanly"),
        ("computing_os_net", "Kernel Panic", "unrecoverable low-level operating system fault halting execution to protect disk consistency"),
        ("computing_os_net", "Deadlock", "concurrency freeze where two tasks wait indefinitely for locks held by each other"),
        ("computing_os_net", "Race Condition", "timing bug where shared state outcome depends unpredictably on concurrent thread scheduling"),
        ("computing_os_net", "Mutex", "mutual exclusion lock permitting only one thread or owner inside a critical section at once"),
        ("computing_os_net", "Binary Search", "fast divide-and-conquer search splitting sorted items in half repeatedly in O(log n) steps"),
        ("computing_os_net", "Recursion", "problem-solving pattern where a function invokes itself on smaller subproblems until reaching a base case"),
        ("computing_os_net", "Queue", "first-in first-out linear collection processing items strictly in arrival order"),
        ("computing_os_net", "Stack", "last-in first-out collection commonly managing function call frames and undo operations"),
        ("computing_os_net", "Tree Structure", "hierarchical graph of parent and child nodes used in file paths, ASTs, and indexes"),
        # Programming & Web
        ("programming_engineering", "REST Endpoint", "named HTTP route accepting validated requests and returning structured status codes and JSON payloads"),
        ("programming_engineering", "Middleware", "composable server layer inspecting or transforming every request and response consistently"),
        ("programming_engineering", "ORM and Raw SQL", "mapping database rows to objects cleanly versus writing explicit parameterized SQL queries"),
        ("programming_engineering", "Index in Database", "auxiliary lookup structure speeding up filtered SQL searches at modest write storage cost"),
        ("programming_engineering", "Foreign Key", "relational constraint enforcing valid parent-child links across SQLite tables"),
        ("programming_engineering", "Cascade Delete", "automatic child row cleanup triggered safely when a referenced parent record is deleted"),
        ("programming_engineering", "Transaction Commit", "durable atomic boundary making all database changes visible together or rolling back cleanly"),
        ("programming_engineering", "Pagination", "fetching large result lists in bounded offset or cursor slices to keep APIs responsive"),
        ("programming_engineering", "Async Event Loop", "non-blocking scheduler handling concurrent I/O streams cleanly within one thread"),
        ("programming_engineering", "Callback Function", "executable function passed as an argument to run after an event or task finishes"),
        ("programming_engineering", "State Hook", "React primitive tracking component state changes and triggering clean UI re-renders"),
        ("programming_engineering", "CSS Grid and Flexbox", "modern responsive browser layout systems aligning multi-column cards and navigation bars"),
        ("programming_engineering", "Bundler Build", "packaging and minifying modular frontend JavaScript and CSS assets for fast browser loading"),
        ("programming_engineering", "Static Linter", "automated code analyzer catching syntax mistakes, unused imports, and risky idioms pre-run"),
        ("programming_engineering", "Type Annotations", "explicit parameter and return type hints clarifying interfaces and catching mismatches early"),
        ("programming_engineering", "Docstring", "clear inline module or function summary documenting purpose, arguments, and return behavior"),
        ("programming_engineering", "Edge Case", "unusual boundary input such as empty strings, zero, negative counts, or missing files"),
        ("programming_engineering", "Semantic Versioning", "three-part MAJOR.MINOR.PATCH numbering communicating compatibility guarantees clearly"),
        # AI & Data Science
        ("ai_ml_data", "Pretraining", "initial self-supervised stage learning general language structure via next-token prediction"),
        ("ai_ml_data", "Instruction Fine-Tuning", "supervised stage teaching a language model to follow user prompts and respond helpfully"),
        ("ai_ml_data", "Benchmark", "standardized evaluation set measuring model accuracy, generalization, and safety objectively"),
        ("ai_ml_data", "Validation Split", "disjoint held-out subset excluded from training so real generalization error stays visible"),
        ("ai_ml_data", "Data Leakage", "accidental overlap between training examples and evaluation sets causing inflated misleading scores"),
        ("ai_ml_data", "Tokenization", "converting raw strings into discrete integer subword or byte IDs readable by embeddings"),
        ("ai_ml_data", "Cross-Entropy Loss", "probability loss metric penalizing confident wrong predictions strongly during language modeling"),
        ("ai_ml_data", "Perplexity", "exponentiated average token cross-entropy indicating how uncertain a language model remains"),
        ("ai_ml_data", "Cosine Similarity", "normalized dot product measuring directional alignment between two embedding vectors"),
        ("ai_ml_data", "Greedy Decoding", "picking the single highest-probability token at each generation step for repeatable replies"),
        ("ai_ml_data", "Top-K Sampling", "restricting random next-token draws strictly to the k highest-scoring candidate tokens"),
        ("ai_ml_data", "Checkpoint", "saved file containing model weights, config metadata, and optimizer or vocabulary state"),
        ("ai_ml_data", "Precision and Recall", "classification metrics measuring positive prediction exactness versus true positive coverage"),
        ("ai_ml_data", "Confusion Matrix", "two-by-two table showing true positives, false positives, true negatives, and false negatives"),
        # Security & Safety
        ("security_privacy", "Access Control List", "explicit permission rule set defining which verified identities and agents may access an entry"),
        ("security_privacy", "Ciphertext", "encrypted output produced by transforming plaintext with a cryptographic cipher and secret key"),
        ("security_privacy", "Secret Key", "confidential credential used to sign cookies, compute HMACs, or encrypt sensitive payloads"),
        ("security_privacy", "HTTPS Certificate", "signed cryptographic credential verifying domain ownership and securing transport encryption"),
        ("security_privacy", "SQL Injection", "input attack exploiting unescaped query concatenation; prevented completely by parameterized queries"),
        ("security_privacy", "Cross-Site Scripting", "injecting malicious scripts into web views; mitigated by strict escaping and safe rendering"),
        ("security_privacy", "Single-Use Token", "authorization approval consumed atomically once so replay attacks fail closed cleanly"),
        ("security_privacy", "Backup Manifest", "structured integrity index recording original hashes, sizes, and paths for reliable rollback"),
        # Math, Physics & Chemistry
        ("math_physics_chem", "Arithmetic Mean", "sum of numeric observations divided by total count to summarize central tendency"),
        ("math_physics_chem", "Median", "middle value of a sorted list resisting distortion from rare extreme spikes"),
        ("math_physics_chem", "Standard Deviation", "square root of variance expressing typical distance of observations from the mean"),
        ("math_physics_chem", "Matrix Multiplication", "core linear algebra operation transforming input vectors across neural network layers"),
        ("math_physics_chem", "Derivative", "instantaneous rate of change measuring slope along a smooth function curve"),
        ("math_physics_chem", "Momentum", "product of object mass and velocity conserved in closed physical collisions"),
        ("math_physics_chem", "Kinetic Energy", "energy of motion equal to one-half mass times velocity squared"),
        ("math_physics_chem", "Potential Energy", "stored energy held by position in a gravitational, elastic, or electric field"),
        ("math_physics_chem", "Thermodynamic Efficiency", "ratio of useful output work divided by total input energy consumed"),
        ("math_physics_chem", "Periodic Table", "tabular arrangement of chemical elements ordered by atomic number and recurring electron shells"),
        ("math_physics_chem", "Oxidation and Reduction", "coupled electron-transfer reactions driving batteries, corrosion, and cellular metabolism"),
        ("math_physics_chem", "Catalyst", "substance speeding up a chemical reaction by lowering activation energy without being consumed"),
        # Biology, Earth & Everyday Science
        ("science_earth_life", "Metabolism", "integrated cellular chemical reactions converting nutrients into energy and structural molecules"),
        ("science_earth_life", "Enzyme", "biological protein catalyst accelerating specific biochemical reactions inside living cells"),
        ("science_earth_life", "Neuron", "excitable nerve cell transmitting electrical impulses and synaptic chemical signals"),
        ("science_earth_life", "Antibiotic vs Antiviral", "antibiotics target bacterial structures cleanly, whereas antivirals disrupt viral replication"),
        ("science_earth_life", "Watershed", "land basin draining rainfall and snowmelt toward a common river, lake, or aquifer"),
        ("science_earth_life", "Carbon Footprint", "total greenhouse gas emissions directly or indirectly associated with compute or daily activity"),
        ("science_earth_life", "Albedo", "fraction of incoming sunlight reflected back into space by snow, clouds, or surfaces"),
        ("science_earth_life", "Atmosphere Layers", "protective gas envelope divided into troposphere, stratosphere, mesosphere, and thermosphere"),
        # Everyday Life, Civics, Health & Communication
        ("everyday_skills_productivity", "Active Recall", "retrieving facts from memory without looking at notes to solidify retention cleanly"),
        ("everyday_skills_productivity", "Balanced Meal", "combination of vegetables, protein, fiber-rich whole grains, healthy fats, and water"),
        ("everyday_skills_productivity", "Ergonomics", "adjusting screen height, chair posture, lighting, and wrist angle to reduce strain"),
        ("everyday_skills_productivity", "Inflation", "broad sustained rise in general price levels reducing purchasing power over time"),
        ("everyday_skills_productivity", "Diversification", "spreading savings across varied assets so one single downturn causes limited damage"),
        ("everyday_skills_productivity", "Net vs Gross Income", "gross income counts total earnings before deductions, whereas net income reflects take-home pay"),
        ("everyday_skills_productivity", "Contract Clarity", "explicit written terms specifying deliverables, payment timing, ownership, and cancellation"),
        ("everyday_skills_productivity", "Conflict Resolution", "identifying shared interests calmly and agreeing on practical fair rules going forward"),
        ("everyday_skills_productivity", "Media Literacy", "verifying primary sources, dates, methodology, and evidence before trusting viral claims"),
        ("everyday_skills_productivity", "First Aid Basics", "checking scene safety, keeping calm, calling emergency services early, and applying clean pressure"),
        ("everyday_skills_productivity", "Travel Checklist", "verifying identification, chargers, backups, offline maps, weather gear, and emergency contacts"),
        ("everyday_skills_productivity", "Daily Reflection", "spending three quiet minutes reviewing wins, lessons, and tomorrow's top priority"),
    ]
    for domain, term, gloss in usable_terms:
        clean_gloss = gloss[0].upper() + gloss[1:]
        pairs.append((
            domain,
            f"Define {term}.",
            f"{term} refers to {gloss}.",
        ))
        pairs.append((
            domain,
            f"What does {term} mean in everyday or practical use?",
            f"{clean_gloss}. Knowing {term} helps you understand and communicate clearly about {domain.replace('_', ' ')}.",
        ))
        pairs.append((
            domain,
            f"Explain {term} concisely.",
            f"In brief, {term} is {gloss}.",
        ))

    # Conversational scenario & utility variations with clear domain vocabulary reinforcement
    everyday_verbs_and_phrases = [
        ("ask", "asking clear questions reduces misunderstandings during daily tasks and software troubleshooting"),
        ("plan", "planning steps ahead of time prevents wasted effort and keeps backups organized"),
        ("check", "checking inputs, permissions, and results catches small mistakes before they compound"),
        ("verify", "verifying outputs against facts ensures answers stay honest and accurate"),
        ("save", "saving work atomically with backups protects files from sudden crashes or power loss"),
        ("share", "sharing information intentionally respects owner privacy and explicit member consent"),
        ("learn", "learning steadily every day connects basic concepts into strong practical intuition"),
        ("build", "building small tested components makes complex software reliable and maintainable"),
        ("review", "reviewing changes before approval catches edge cases and security regressions early"),
        ("restore", "restoring from verified backups returns modified workspaces safely to known-good state"),
        ("measure", "measuring latency, accuracy, and resource usage guides real improvements over guesswork"),
        ("simplify", "simplifying long explanations with concrete examples helps anyone understand quickly"),
        ("compare", "comparing options side by side clarifies cost, safety, speed, and maintainability"),
        ("organize", "organizing notes and tasks by domain keeps personal, family, and work context clean"),
        ("protect", "protecting keys, user data, and model weights requires strict access control boundaries"),
        ("focus", "focusing on one verified milestone at a time beats rushing several unfinished changes"),
        ("listen", "listening attentively confirms intent before acting on ambiguous requests"),
        ("explain", "explaining why a decision matters helps teammates collaborate with confidence"),
        ("improve", "improving models and knowledge relies on clean held-out validation rather than guessing"),
        ("finish", "finishing cleanly means running final tests and verifying nothing unintended changed"),
    ]
    for verb, sentence in everyday_verbs_and_phrases:
        pairs.append((
            "conversation_daily",
            f"Why does it help to {verb} carefully?",
            f"In everyday work and conversation, {sentence}.",
        ))
        pairs.append((
            "conversation_daily",
            f"Give me a quick reminder about how to {verb} well.",
            f"Remember that {sentence}.",
        ))

    return pairs


def build_v2_corpus(
    target_total_words=52000,
    heldout_ratio=0.07,
    seed=42,
):
    raw_records = []
    seen = set()

    def add_record(domain, prompt, answer, source):
        p = " ".join(str(prompt).strip().split())
        a = " ".join(str(answer).strip().split())
        if not p or not a:
            return
        key = (p.lower(), a.lower())
        if key in seen:
            return
        seen.add(key)
        words = _word_count(p) + _word_count(a)
        raw_records.append({
            "domain": domain,
            "prompt": p,
            "answer": a,
            "source": source,
            "words": words,
        })

    # 1. Bespoke normal conversation & StarV context/memory pairs
    for p, a in CONVERSATION_PAIRS:
        add_record("conversation_daily", p, a, "v2_conversation")

    # 2. Curated multi-domain concept expansion + everyday practical scenarios
    for domain, p, a in _expand_concepts():
        add_record(domain, p, a, "v2_domain_catalog")

    # 3. Existing StarV core, knowledge, and lesson pairs
    for p, a in build_training_corpus():
        add_record("starv_core_legacy_corpus", p, a, "v1_base_corpus")

    # Shuffle deterministically while preserving domain balance, then if total words < target,
    # generate additional clean conversational follow-up paraphrases / cross-domain synthesis pairs
    # without repeating exact strings.
    current_words = sum(r["words"] for r in raw_records)
    if current_words < target_total_words:
        # Synthesize distinct cross-domain study & everyday conversation follow-up cards
        idx = 0
        concepts_pool = list(CONCEPT_CATALOG)
        while current_words < target_total_words and idx < len(concepts_pool) * 3:
            domain, name, definition, mechanism, example, tip, comparison = concepts_pool[
                idx % len(concepts_pool)
            ]
            variant = idx // len(concepts_pool)
            if variant == 0:
                p = f"Could you walk me through {name} as a quick study review?"
                a = f"Sure. {definition} How it works: {mechanism} Keep in mind: {tip}"
            elif variant == 1:
                p = f"How would you describe {name} to someone learning {domain.replace('_', ' ')}?"
                a = f"Think of {name} like this: {definition} For instance, {example[0].lower() + example[1:]}"
            else:
                p = f"What mistake should I avoid with {name}?"
                a = f"Tip for {name}: {tip} Remember also that {comparison[0].lower() + comparison[1:]}"
            before_count = len(raw_records)
            add_record(domain, p, a, "v2_review_cards")
            if len(raw_records) > before_count:
                current_words += raw_records[-1]["words"]
            idx += 1

    # Trim cleanly if well above target_total_words? Keep within [target_total_words, target_total_words + 1500]
    # while prioritizing all curated conversation & domain pairs first.
    if current_words > target_total_words + 1500:
        selected = []
        running = 0
        # Keep conversation_daily & v1_base_corpus guaranteed first
        priority = [r for r in raw_records if r["domain"] == "conversation_daily" or r["source"] == "v1_base_corpus"]
        rest = [r for r in raw_records if not (r["domain"] == "conversation_daily" or r["source"] == "v1_base_corpus")]
        rng = random.Random(seed)
        rng.shuffle(rest)
        for rec in priority + rest:
            if running >= target_total_words and rec not in priority:
                continue
            selected.append(rec)
            running += rec["words"]
        raw_records = selected

    # Stratified train / held-out split by domain ensuring prompt uniqueness across splits
    by_domain = {}
    for rec in raw_records:
        by_domain.setdefault(rec["domain"], []).append(rec)

    rng = random.Random(seed)
    train_records = []
    heldout_records = []
    seen_train_prompts = set()

    for domain in sorted(by_domain):
        items = list(by_domain[domain])
        rng.shuffle(items)
        n_hold = max(1, int(round(len(items) * heldout_ratio))) if len(items) >= 8 else 0
        hold_slice = items[:n_hold]
        train_slice = items[n_hold:]
        for item in train_slice:
            seen_train_prompts.add(item["prompt"].lower())
            train_records.append(item)
        for item in hold_slice:
            if item["prompt"].lower() not in seen_train_prompts:
                heldout_records.append(item)
            else:
                train_records.append(item)

    rng.shuffle(train_records)
    rng.shuffle(heldout_records)
    return train_records, heldout_records


def write_corpus():
    train_records, heldout_records = build_v2_corpus(
        target_total_words=52000,
        heldout_ratio=0.07,
        seed=42,
    )

    CORPUS_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CORPUS_TRAIN_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with CORPUS_HELDOUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for rec in heldout_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_records = train_records + heldout_records
    domain_words = Counter()
    domain_counts = Counter()
    vocab_words = set()
    for rec in all_records:
        domain_words[rec["domain"]] += rec["words"]
        domain_counts[rec["domain"]] += 1
        vocab_words.update((rec["prompt"] + " " + rec["answer"]).lower().split())

    summary = {
        "total_pairs": len(all_records),
        "train_pairs": len(train_records),
        "heldout_pairs": len(heldout_records),
        "total_words": sum(r["words"] for r in all_records),
        "train_words": sum(r["words"] for r in train_records),
        "heldout_words": sum(r["words"] for r in heldout_records),
        "unique_whitespace_tokens": len(vocab_words),
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_words": dict(sorted(domain_words.items())),
        "train_heldout_prompt_overlap": len(
            {r["prompt"].lower() for r in train_records}
            & {r["prompt"].lower() for r in heldout_records}
        ),
    }
    CORPUS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    write_corpus()
