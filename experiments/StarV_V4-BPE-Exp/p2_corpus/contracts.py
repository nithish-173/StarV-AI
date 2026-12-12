"""P2 corpus collection contracts, quotas, provenance policy, and immutable schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Optional

P2_PIPELINE_VERSION = "2.0.0"

# P1 V1.1 Approved New Prose Corpus Word Targets (strictly separate from 960 baseline).
PROSE_WORD_TARGETS: MappingProxyType[str, int] = MappingProxyType(
    {
        "english_general_knowledge_communication": 20_000,
        "english_science_technology": 15_000,
        "tamil": 20_000,
        "tanglish": 20_000,
        "cs_technical_explanations": 15_000,
        "reasoning_instructions": 10_000,
    }
)
TOTAL_NEW_PROSE_WORD_TARGET = sum(PROSE_WORD_TARGETS.values())  # 100,000

# P1 V1.1 / V1.3 Approved Code Lexical Token Targets (never mixed into prose word counts).
CODE_LEXICAL_TOKEN_TARGETS: MappingProxyType[str, int] = MappingProxyType(
    {
        "python": 4_000,
        "c_cpp_java": 4_000,
        "javascript_html_css": 3_000,
        "sql_database": 2_000,
        "json_xml_config": 2_000,
        "shell": 2_000,
        "algorithms_pseudocode": 2_000,
        "paths_operators_identifiers": 1_000,
    }
)
TOTAL_CODE_LEXICAL_TOKEN_TARGET = sum(CODE_LEXICAL_TOKEN_TARGETS.values())  # 20,000

# Mapping between fine-grained P2 subcategories and top-level corpus domain ("prose" vs "code").
CATEGORY_KIND_BY_SUBCATEGORY: MappingProxyType[str, str] = MappingProxyType(
    {
        **{subcat: "prose" for subcat in PROSE_WORD_TARGETS},
        **{subcat: "code" for subcat in CODE_LEXICAL_TOKEN_TARGETS},
    }
)

# P1 V1.1 Section 2 Source Policy.
ALLOWED_ORIGIN_TYPES = frozenset(
    {
        "original",
        "public_domain",
        "open_license_technical",
        "permission_verified",
        "user_supplied_verified",
    }
)

DISALLOWED_ORIGIN_TYPES = frozenset(
    {
        "unknown_license",
        "private_conversation",
        "unverified_copyright",
        "web_scraping",
        "external_api",
        "starv_protected_internal",
    }
)

DISALLOWED_LICENSE_MARKERS = frozenset(
    {
        "",
        "unknown",
        "unverified",
        "proprietary",
        "all rights reserved",
        "private",
        "scraped",
        "none",
        "n/a",
    }
)

SUPPORTED_FILE_LANGUAGE_BY_EXT: MappingProxyType[str, tuple[str, Optional[str]]] = MappingProxyType(
    {
        ".py": ("python", None),
        ".c": ("c", None),
        ".h": ("c", None),
        ".cpp": ("cpp", None),
        ".hpp": ("cpp", None),
        ".java": ("java", None),
        ".js": ("javascript", None),
        ".mjs": ("javascript", None),
        ".html": ("html", None),
        ".htm": ("html", None),
        ".css": ("css", None),
        ".sql": ("sql", "sqlite"),
        ".json": ("json", None),
        ".xml": ("xml", None),
        ".ini": ("ini", None),
        ".cfg": ("ini", None),
        ".toml": ("toml", None),
        ".yaml": ("yaml", None),
        ".yml": ("yaml", None),
        ".sh": ("bash", None),
        ".ps1": ("powershell", None),
        ".bat": ("batch", None),
        ".cmd": ("batch", None),
    }
)

CODE_SUBCATEGORY_BY_LANGUAGE: MappingProxyType[str, str] = MappingProxyType(
    {
        "python": "python",
        "c": "c_cpp_java",
        "cpp": "c_cpp_java",
        "java": "c_cpp_java",
        "javascript": "javascript_html_css",
        "html": "javascript_html_css",
        "css": "javascript_html_css",
        "sql": "sql_database",
        "json": "json_xml_config",
        "xml": "json_xml_config",
        "ini": "json_xml_config",
        "toml": "json_xml_config",
        "yaml": "json_xml_config",
        "bash": "shell",
        "powershell": "shell",
        "batch": "shell",
        "pseudocode": "algorithms_pseudocode",
        "paths": "paths_operators_identifiers",
    }
)


@dataclass(frozen=True, slots=True)
class ProseCountMetrics:
    """Deterministic P2 prose counting telemetry without normalizing source text."""

    prose_word_count: int
    utf8_byte_count: int
    sha256_raw: str
    nfc_status: bool
    nfkc_status: bool
    has_tamil_script: bool
    tamil_char_count: int
    tamil_combining_mark_count: int
    script_mix: str


@dataclass(frozen=True, slots=True)
class CodeCountMetrics:
    """Deterministic P1 V1.3 code counting telemetry strictly separated from prose."""

    code_lexical_token_count: int
    separated_prose_word_count: int
    separated_comment_word_count: int
    utf8_byte_count: int
    sha256_raw: str
    language: str
    dialect: Optional[str]
    lexer_name: str
    lexer_version: str
    normalization_version: str
    grammar_version: Optional[str]


@dataclass(frozen=True, slots=True)
class P2CorpusRecord:
    """Schema-validated P2 record carrying provenance, counts, and integrity hashes."""

    record_id: str
    domain: str  # "prose" or "code"
    subcategory: str
    language_mix: str
    script_mix: str
    source_provenance: str
    origin_type: str
    license_or_permission: str
    document_id: str
    sha256_raw: str
    utf8_byte_count: int
    prose_word_count: int
    code_lexical_token_count: int
    bpe_token_count: Optional[int]
    nfc_status: bool
    nfkc_status: bool
    code_language: Optional[str]
    dialect: Optional[str]
    timestamp: str
    text: str
    near_duplicate_warning: Optional[dict[str, object]] = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id,
            "domain": self.domain,
            "subcategory": self.subcategory,
            "language_mix": self.language_mix,
            "script_mix": self.script_mix,
            "source_provenance": self.source_provenance,
            "origin_type": self.origin_type,
            "license_or_permission": self.license_or_permission,
            "document_id": self.document_id,
            "sha256_raw": self.sha256_raw,
            "utf8_byte_count": self.utf8_byte_count,
            "prose_word_count": self.prose_word_count,
            "code_lexical_token_count": self.code_lexical_token_count,
            "bpe_token_count": self.bpe_token_count,
            "nfc_status": self.nfc_status,
            "nfkc_status": self.nfkc_status,
            "code_language": self.code_language,
            "dialect": self.dialect,
            "timestamp": self.timestamp,
            "text": self.text,
            "near_duplicate_warning": self.near_duplicate_warning,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class P2RejectedRecord:
    """Fail-closed rejection audit entry written when a candidate fails validation or policy."""

    candidate_ref: str
    reason: str
    category_or_subcategory: str
    source_provenance: str
    sha256_raw: Optional[str]
    timestamp: str

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_ref": self.candidate_ref,
            "reason": self.reason,
            "category_or_subcategory": self.category_or_subcategory,
            "source_provenance": self.source_provenance,
            "sha256_raw": self.sha256_raw,
            "timestamp": self.timestamp,
        }
