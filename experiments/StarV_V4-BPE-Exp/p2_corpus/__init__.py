"""StarV V4-BPE-Exp P2 Corpus Collection architecture and validation entrypoints."""

from .contracts import (
    ALLOWED_ORIGIN_TYPES,
    CODE_LEXICAL_TOKEN_TARGETS,
    DISALLOWED_ORIGIN_TYPES,
    P2_PIPELINE_VERSION,
    P2CorpusRecord,
    P2RejectedRecord,
    PROSE_WORD_TARGETS,
    TOTAL_CODE_LEXICAL_TOKEN_TARGET,
    TOTAL_NEW_PROSE_WORD_TARGET,
)
from .counters import CorpusCountError, analyze_code_text, analyze_prose_text, detect_script_profile
from .dedup import DuplicateCheckResult, DuplicateReviewer
from .ingestion import (
    DEFAULT_P2_CORPUS_DIR,
    P2CorpusCollector,
    discover_approved_local_open_sources,
    validate_source_policy,
)
from .isolation import (
    BaselineSnapshot,
    ProtectedIsolationError,
    assert_source_not_protected,
    load_baseline_snapshot,
    verify_protected_checkpoints,
)

__all__ = [
    "ALLOWED_ORIGIN_TYPES",
    "BaselineSnapshot",
    "CODE_LEXICAL_TOKEN_TARGETS",
    "CorpusCountError",
    "DEFAULT_P2_CORPUS_DIR",
    "DISALLOWED_ORIGIN_TYPES",
    "DuplicateCheckResult",
    "DuplicateReviewer",
    "P2CorpusCollector",
    "P2CorpusRecord",
    "P2RejectedRecord",
    "P2_PIPELINE_VERSION",
    "PROSE_WORD_TARGETS",
    "ProtectedIsolationError",
    "TOTAL_CODE_LEXICAL_TOKEN_TARGET",
    "TOTAL_NEW_PROSE_WORD_TARGET",
    "analyze_code_text",
    "analyze_prose_text",
    "assert_source_not_protected",
    "detect_script_profile",
    "discover_approved_local_open_sources",
    "load_baseline_snapshot",
    "validate_source_policy",
    "verify_protected_checkpoints",
]
