"""Independent Semantic Benchmark Workflow V1.

Foundation only. This module is intentionally side-effect-free on import.
It does not generate benchmark records, run tests, load models, perform
inference, train models, or modify existing project assets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping


WORKFLOW_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROTECTED_SHA256 = {
    "ai_core/semantic_pair_transformer_v7_5.pt":
        "3C74EFC5C68EC7EEA311716463B90F044A21051EFE5DF6AFA9BDA4EC59DE924E",
    "ai_core/semantic_pair_transformer_v7_5_vocabulary.json":
        "E111AFAC75B38BB810CA4EC9A1D9EFF6C88CB78CED368C1361C3F2F18CB6D49B",
    "learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py":
        "F4039A8B8913330F68972477A5BA39522983EED84B26376B96CF48D93C64A85F",
    "learning/dataset/semantic_pair_tokenizer_v7.py":
        "B37429B7DB4BBE2FEEB130C462697F1178BB984C37B9198DABE8FDCE68B3AAC2",
    "learning/dataset/semantic_pairs.jsonl":
        "1D0A4DCC7CB4C1038C88C574E0D1CEAEB0B1DC433BC6AA5DF317945CD892E5B3",
    "learning/dataset/paraphrase_pairs.jsonl":
        "6108498A489BBC72FFC05CC27B5B478B4E8E0DA159F22CA072636674D7511B00",
    "learning/dataset/semantic_targeted_v3_pairs.jsonl":
        "B660D0C98B00CC5FA98096CCC8F2BCA25D03E05563A94F5F073A9920DED0461C",
    "learning/dataset/semantic_positive_augmentation_v7_1.jsonl":
        "E050CBCB1572512C01EBBBE669BB1B5EB4B6B3E0FF3459621826E76E7CE9441A",
    "learning/dataset/semantic_targeted_v7_2_pairs.jsonl":
        "14A3F994F2F205556BD97693AD6FE8568E44FA8945D09A4353B014C1D659730C",
    "learning/dataset/semantic_entity_generalization_v7_4.jsonl":
        "E9C58A8FE6481AB623FBDC622358DCB90616138B33B668B7B988F55E52403724",
    "learning/dataset/semantic_relation_equivalence_v7_5.jsonl":
        "7AF8DB1EE702B828457E9639F3F4F9E335922E9EEEA31F09F1825F8B317C4DE4",
    "learning/dataset/semantic_expansion_v1_approved.jsonl":
        "3B9C3EBDD9426367314225686C8F7016624483D8FC807DC5D4D5F8CBFD8CF375",
}

AUTHORIZED_NEW_FILES = frozenset({
    "learning/evaluation/independent_semantic_benchmark_workflow_v1.py",
})


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file without modifying it."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_project_path(relative_path: str) -> Path:
    """Resolve a relative path and reject paths outside the project root."""
    candidate = (PROJECT_ROOT / relative_path).resolve()
    root = PROJECT_ROOT.resolve()

    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path escapes the Personal-AI project root.") from exc

    return candidate


def validate_write_target(relative_path: str) -> Path:
    """Allow only explicitly listed future workflow write targets."""
    normalized = str(relative_path).replace("\\", "/").strip("/")

    if normalized not in AUTHORIZED_NEW_FILES:
        raise PermissionError("Write target is not on the approved allowlist.")

    if normalized in PROTECTED_SHA256:
        raise PermissionError("Protected assets are read-only.")

    target = resolve_project_path(normalized)

    if target.exists():
        raise FileExistsError("Refusing to overwrite an existing file.")

    return target


def verify_protected_assets() -> dict[str, Any]:
    """Compare protected project files against the recorded baseline hashes."""
    results: dict[str, str] = {}

    for relative_path, expected_hash in PROTECTED_SHA256.items():
        path = resolve_project_path(relative_path)

        if not path.is_file():
            results[relative_path] = "MISSING"
            continue

        actual_hash = sha256_file(path)
        results[relative_path] = (
            "PASS" if actual_hash == expected_hash else "HASH_MISMATCH"
        )

    return {
        "passed": all(status == "PASS" for status in results.values()),
        "files": results,
    }


def read_json_file(path: Path) -> Any:
    """Read a JSON file without changing it."""
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records and report malformed lines instead of skipping them."""
    records: list[dict[str, Any]] = []

    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"JSONL line {line_number} must contain a JSON object."
                )

            records.append(record)

    return records


def validate_required_fields(
    record: Mapping[str, Any],
    required_fields: Iterable[str],
) -> list[str]:
    """Return required fields that are absent or contain null values."""
    return [
        field
        for field in required_fields
        if field not in record or record[field] is None
    ]


def require_explicit_authorization(
    approved: bool,
    operation: str,
) -> None:
    """Block an operation unless its caller supplies explicit approval."""
    if approved is not True:
        raise PermissionError(
            f"Explicit approval is required for operation: {operation}"
        )

    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("An operation description is required.")


def run_read_only_preflight() -> dict[str, Any]:
    """Check the project root and protected-file integrity without writing."""
    root_exists = PROJECT_ROOT.is_dir()
    protected = verify_protected_assets() if root_exists else {
        "passed": False,
        "files": {},
    }

    return {
        "workflow_version": WORKFLOW_VERSION,
        "project_root_exists": root_exists,
        "protected_assets": protected,
        "passed": root_exists and protected["passed"],
    }

# I6_3_H2_H3_IMPLEMENTATION
# H2: allocation and structural validation.
# H3: independent human review and revision history.
# This section validates supplied records; it does not generate benchmark data.

from collections import Counter


BENCHMARK_CATEGORIES = (
    "CPU",
    "DISPLAY",
    "RAM",
    "KEYBOARD",
    "SSD",
    "OS",
)

BENCHMARK_FACTORS = (
    "KNOWN_BASELINE",
    "UNSEEN_ENTITY",
    "UNSEEN_RELATION",
    "SEEN_ENTITY_UNSEEN_RELATION",
    "UNSEEN_ENTITY_SEEN_RELATION",
    "BOTH_UNSEEN",
    "REVERSED",
    "DIFFERENT_CONTROL",
)

BENCHMARK_LABELS = frozenset({"SAME", "DIFFERENT"})

REVIEW_STATUSES = frozenset({"PENDING", "APPROVED", "REJECTED"})
REVIEW_DECISIONS = frozenset({"ACCEPT", "REVISE", "REJECT"})
REVIEW_CONFIDENCE_LEVELS = frozenset({"HIGH", "MEDIUM", "LOW"})

REQUIRED_REVIEW_FIELDS = (
    "author_id",
    "reviewer_id",
    "review_timestamp",
    "review_status",
    "review_evidence",
    "review_rationale",
    "review_confidence",
    "review_limitations",
    "review_notes",
    "revision_history",
)


def normalize_benchmark_label(value: Any) -> str:
    """Normalize supported benchmark label representations."""
    if isinstance(value, bool):
        return "SAME" if value else "DIFFERENT"

    if isinstance(value, (int, float)) and value in (0, 1):
        return "SAME" if value == 1 else "DIFFERENT"

    if isinstance(value, str):
        normalized = value.strip().upper()

        if normalized in {"1", "SAME", "EQUIVALENT", "POSITIVE"}:
            return "SAME"

        if normalized in {"0", "DIFFERENT", "NEGATIVE", "NON_EQUIVALENT"}:
            return "DIFFERENT"

    raise ValueError(f"Unsupported benchmark label: {value!r}")


def extract_benchmark_pair(record: Mapping[str, Any]) -> tuple[str, str]:
    """Extract a sentence pair from supported pair-field conventions."""
    field_pairs = (
        ("sentence_a", "sentence_b"),
        ("text_a", "text_b"),
        ("a", "b"),
    )

    for left_key, right_key in field_pairs:
        if left_key in record and right_key in record:
            left = record[left_key]
            right = record[right_key]

            if not isinstance(left, str) or not left.strip():
                raise ValueError(f"{left_key} must be a non-empty string.")

            if not isinstance(right, str) or not right.strip():
                raise ValueError(f"{right_key} must be a non-empty string.")

            return left, right

    raise ValueError(
        "Record requires sentence_a/sentence_b, text_a/text_b, or a/b."
    )


def _benchmark_pair_identity(left: str, right: str) -> tuple[str, str]:
    """Create an unordered pair identity, preserving punctuation."""
    normalized_left = " ".join(left.casefold().split())
    normalized_right = " ".join(right.casefold().split())
    return tuple(sorted((normalized_left, normalized_right)))


def validate_h2_allocation(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate the complete 144-record allocation without repairing it."""
    records = list(records)
    errors: list[str] = []

    category_counts = Counter()
    factor_counts = Counter()
    cell_counts = Counter()
    cell_labels = Counter()
    category_labels = Counter()
    factor_labels = Counter()
    label_counts = Counter()
    record_ids = set()
    pair_identities = {}

    if len(records) != 144:
        errors.append(f"Expected 144 records; found {len(records)}.")

    for index, record in enumerate(records):
        location = f"record[{index}]"

        if not isinstance(record, Mapping):
            errors.append(f"{location}: record must be an object.")
            continue

        record_id = record.get("record_id", record.get("id"))

        if not isinstance(record_id, str) or not record_id.strip():
            errors.append(f"{location}: missing non-empty record_id/id.")
        elif record_id in record_ids:
            errors.append(f"{location}: duplicate record ID {record_id!r}.")
        else:
            record_ids.add(record_id)

        category = record.get("category")
        factor = record.get("factor")

        if category not in BENCHMARK_CATEGORIES:
            errors.append(f"{location}: invalid category {category!r}.")
        else:
            category_counts[category] += 1

        if factor not in BENCHMARK_FACTORS:
            errors.append(f"{location}: invalid factor {factor!r}.")
        else:
            factor_counts[factor] += 1

        label = None
        try:
            label = normalize_benchmark_label(record.get("label"))
        except ValueError as exc:
            errors.append(f"{location}: {exc}")

        if label is not None:
            label_counts[label] += 1

            if category in BENCHMARK_CATEGORIES:
                category_labels[(category, label)] += 1

            if factor in BENCHMARK_FACTORS:
                factor_labels[(factor, label)] += 1

            if category in BENCHMARK_CATEGORIES and factor in BENCHMARK_FACTORS:
                cell_counts[(category, factor)] += 1
                cell_labels[(category, factor, label)] += 1

        try:
            left, right = extract_benchmark_pair(record)
            identity = _benchmark_pair_identity(left, right)

            if identity in pair_identities:
                errors.append(
                    f"{location}: unordered pair duplicates "
                    f"{pair_identities[identity]!r}."
                )
            else:
                pair_identities[identity] = record_id or location

        except ValueError as exc:
            errors.append(f"{location}: {exc}")

    for category in BENCHMARK_CATEGORIES:
        if category_counts[category] != 24:
            errors.append(
                f"{category}: expected 24 records; found {category_counts[category]}."
            )

        for label in BENCHMARK_LABELS:
            expected = 12
            actual = category_labels[(category, label)]

            if actual != expected:
                errors.append(
                    f"{category}/{label}: expected {expected}; found {actual}."
                )

        for factor in BENCHMARK_FACTORS:
            actual = cell_counts[(category, factor)]

            if actual != 3:
                errors.append(
                    f"{category}/{factor}: expected 3 records; found {actual}."
                )

    for factor in BENCHMARK_FACTORS:
        if factor_counts[factor] != 18:
            errors.append(
                f"{factor}: expected 18 records; found {factor_counts[factor]}."
            )

        for label in BENCHMARK_LABELS:
            actual = factor_labels[(factor, label)]

            if factor == "REVERSED":
                expected = 18 if label == "SAME" else 0
            elif factor == "DIFFERENT_CONTROL":
                expected = 0 if label == "SAME" else 18
            else:
                expected = 9

            if actual != expected:
                errors.append(
                    f"{factor}/{label}: expected {expected}; found {actual}."
                )

    for label in BENCHMARK_LABELS:
        if label_counts[label] != 72:
            errors.append(
                f"Overall {label}: expected 72; found {label_counts[label]}."
            )

    return {
        "passed": not errors,
        "record_count": len(records),
        "category_counts": dict(category_counts),
        "factor_counts": dict(factor_counts),
        "label_counts": dict(label_counts),
        "errors": errors,
    }


def validate_h3_review_records(
    records: Iterable[Mapping[str, Any]],
    require_all_approved: bool = False,
) -> dict[str, Any]:
    """Validate independent-review metadata and full history consistency."""
    records = list(records)
    errors: list[str] = []
    status_counts = Counter()

    if require_all_approved and len(records) != 144:
        errors.append(
            f"Strict review readiness requires 144 records; found {len(records)}."
        )

    status_for_decision = {
        "ACCEPT": "APPROVED",
        "REVISE": "PENDING",
        "REJECT": "REJECTED",
    }

    for index, record in enumerate(records):
        location = f"record[{index}]"

        if not isinstance(record, Mapping):
            errors.append(f"{location}: record must be an object.")
            continue

        missing = [
            field for field in REQUIRED_REVIEW_FIELDS
            if field not in record
        ]
        if missing:
            errors.append(f"{location}: missing fields {missing}.")
            continue

        author = record.get("author_id")
        reviewer = record.get("reviewer_id")
        status = record.get("review_status")
        history = record.get("revision_history")

        if not isinstance(author, str) or not author.strip():
            errors.append(f"{location}: author_id must be non-empty.")
            author_key = None
        else:
            author_key = author.strip().casefold()

        if status not in REVIEW_STATUSES:
            errors.append(f"{location}: invalid review_status {status!r}.")
            continue
        status_counts[status] += 1

        if not isinstance(history, list):
            errors.append(f"{location}: revision_history must be a list.")
            continue

        seen_reviewers = set()

        for history_index, entry in enumerate(history):
            entry_location = f"{location}: history entry {history_index}"

            if not isinstance(entry, Mapping):
                errors.append(f"{entry_location} must be an object.")
                continue

            history_reviewer = entry.get("reviewer_id")
            history_decision = entry.get("decision")

            if not isinstance(history_reviewer, str) or not history_reviewer.strip():
                errors.append(f"{entry_location} lacks reviewer_id.")
            else:
                reviewer_key = history_reviewer.strip().casefold()
                if author_key is not None and reviewer_key == author_key:
                    errors.append(f"{entry_location}: author cannot review their own record.")
                if reviewer_key in seen_reviewers:
                    errors.append(f"{entry_location}: reviewer was already used.")
                seen_reviewers.add(reviewer_key)

            if history_decision not in REVIEW_DECISIONS:
                errors.append(f"{entry_location} has invalid decision.")

            if not isinstance(entry.get("review_timestamp"), str) or not entry.get("review_timestamp", "").strip():
                errors.append(f"{entry_location} lacks timestamp.")

            if not isinstance(entry.get("review_evidence"), str) or not entry.get("review_evidence", "").strip():
                errors.append(f"{entry_location} lacks evidence.")

            if not isinstance(entry.get("review_rationale"), str) or not entry.get("review_rationale", "").strip():
                errors.append(f"{entry_location} lacks rationale.")

            if entry.get("review_confidence") not in REVIEW_CONFIDENCE_LEVELS:
                errors.append(f"{entry_location} has invalid confidence.")

        for history_index, entry in enumerate(history[:-1]):
            if isinstance(entry, Mapping) and entry.get("decision") != "REVISE":
                errors.append(
                    f"{location}: only REVISE decisions may precede the final history entry."
                )

        if not history:
            if status != "PENDING":
                errors.append(f"{location}: completed review requires history.")

            for field in (
                "reviewer_id", "review_timestamp",
                "review_evidence", "review_rationale",
                "review_limitations", "review_notes",
            ):
                value = record.get(field)
                if value not in (None, ""):
                    errors.append(
                        f"{location}: {field} must be empty before the first review."
                    )

            if record.get("review_confidence") not in (None, ""):
                errors.append(f"{location}: confidence must be empty before the first review.")

        else:
            latest = history[-1]
            if not isinstance(latest, Mapping):
                errors.append(f"{location}: latest history entry is invalid.")
            else:
                latest_decision = latest.get("decision")
                expected_status = status_for_decision.get(latest_decision)

                if expected_status != status:
                    errors.append(
                        f"{location}: status {status!r} does not match latest "
                        f"decision {latest_decision!r}."
                    )

                field_map = {
                    "reviewer_id": "reviewer_id",
                    "review_timestamp": "review_timestamp",
                    "review_evidence": "review_evidence",
                    "review_rationale": "review_rationale",
                    "review_confidence": "review_confidence",
                    "review_limitations": "review_limitations",
                    "review_notes": "review_notes",
                }
                for record_field, history_field in field_map.items():
                    if record.get(record_field, "") != latest.get(history_field, ""):
                        errors.append(
                            f"{location}: {record_field} does not match latest history."
                        )

        if status == "PENDING" and require_all_approved:
            errors.append(f"{location}: review is still PENDING.")

        if status == "REJECTED" and require_all_approved:
            errors.append(f"{location}: rejected record cannot enter approved benchmark.")

    return {
        "passed": not errors,
        "record_count": len(records),
        "status_counts": dict(status_counts),
        "all_approved": (
            len(records) == 144
            and status_counts["APPROVED"] == 144
            and status_counts["PENDING"] == 0
            and status_counts["REJECTED"] == 0
        ),
        "errors": errors,
    }



def apply_review_decision(
    record: Mapping[str, Any],
    decision: str,
    reviewer_id: str,
    review_timestamp: str,
    review_evidence: str,
    review_rationale: str,
    review_confidence: str,
    review_limitations: str = "",
    review_notes: str = "",
) -> dict[str, Any]:
    """Append a review decision only to a valid PENDING record."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping.")

    if record.get("review_status") != "PENDING":
        raise ValueError("Only PENDING records may receive a review decision.")

    current_validation = validate_h3_review_records([record])
    if not current_validation["passed"]:
        raise ValueError(
            "Existing review metadata is inconsistent: "
            + "; ".join(current_validation["errors"])
        )

    decision = decision.strip().upper() if isinstance(decision, str) else ""
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"Invalid review decision: {decision!r}.")

    author_id = record.get("author_id")
    if not isinstance(author_id, str) or not author_id.strip():
        raise ValueError("A non-empty author_id is required.")

    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError("A non-empty reviewer_id is required.")

    if reviewer_id.strip().casefold() == author_id.strip().casefold():
        raise ValueError("The author cannot review their own record.")

    if not isinstance(review_timestamp, str) or not review_timestamp.strip():
        raise ValueError("A review timestamp is required.")
    if not isinstance(review_evidence, str) or not review_evidence.strip():
        raise ValueError("Review evidence is required.")
    if not isinstance(review_rationale, str) or not review_rationale.strip():
        raise ValueError("Review rationale is required.")
    if review_confidence not in REVIEW_CONFIDENCE_LEVELS:
        raise ValueError("Confidence must be HIGH, MEDIUM, or LOW.")

    history = list(record.get("revision_history", []))
    previous_reviewers = {
        entry["reviewer_id"].strip().casefold()
        for entry in history
    }
    if reviewer_id.strip().casefold() in previous_reviewers:
        raise ValueError(
            "A reviewer who previously reviewed this record cannot review it again."
        )

    updated = dict(record)
    updated_history = list(history)
    entry = {
        "decision": decision,
        "reviewer_id": reviewer_id,
        "review_timestamp": review_timestamp,
        "review_evidence": review_evidence,
        "review_rationale": review_rationale,
        "review_confidence": review_confidence,
        "review_limitations": review_limitations,
        "review_notes": review_notes,
    }
    updated_history.append(entry)

    updated.update({
        "reviewer_id": reviewer_id,
        "review_timestamp": review_timestamp,
        "review_status": {
            "ACCEPT": "APPROVED",
            "REVISE": "PENDING",
            "REJECT": "REJECTED",
        }[decision],
        "review_evidence": review_evidence,
        "review_rationale": review_rationale,
        "review_confidence": review_confidence,
        "review_limitations": review_limitations,
        "review_notes": review_notes,
        "revision_history": updated_history,
    })

    return updated



def is_h3_approved_record(record: Mapping[str, Any]) -> bool:
    """Return whether one record is eligible under the H3 approval rules."""
    if not isinstance(record, Mapping):
        return False
    result = validate_h3_review_records([record], require_all_approved=False)
    return (
        result["passed"]
        and record.get("review_status") == "APPROVED"
    )

# H4: Novelty and vocabulary audit.
H4_NOVELTY_VALUES = frozenset({
    "KNOWN", "UNSEEN_EXPRESSION", "UNSEEN_CONCEPT"
})
H4_VOCABULARY_STATUSES = frozenset({
    "IN_VOCABULARY", "OOV", "MIXED"
})

H4_EXPECTED_VOCABULARY_VERSION = "7.5"
H4_REQUIRED_SPECIAL_TOKENS = {
    0: "<PAD>",
    1: "<UNK>",
    2: "<BOS>",
    3: "<EOS>",
    153: "<SEP>",
}
H4_EXCLUDED_SPECIAL_TOKEN_IDS = frozenset({0, 2, 3, 153})

H4_FACTOR_NOVELTY = {
    "KNOWN_BASELINE": ("KNOWN", "KNOWN"),
    "UNSEEN_ENTITY": ("UNSEEN_CONCEPT", "KNOWN"),
    "UNSEEN_RELATION": ("KNOWN", "UNSEEN_CONCEPT"),
    "SEEN_ENTITY_UNSEEN_RELATION": ("KNOWN", "UNSEEN_EXPRESSION"),
    "UNSEEN_ENTITY_SEEN_RELATION": ("UNSEEN_EXPRESSION", "KNOWN"),
    "BOTH_UNSEEN": ("UNSEEN_CONCEPT", "UNSEEN_CONCEPT"),
}
REQUIRED_H4_FIELDS = (
    "entity_novelty",
    "relation_novelty",
    "vocabulary_status",
)


def normalize_v7_5_text(text: Any) -> str:
    """Apply the specification's exact V7.5 text normalization."""
    if not isinstance(text, str):
        raise TypeError("Text input must be a string.")
    normalized = text.lower().strip()
    if not normalized:
        raise ValueError("Text input must not be empty.")
    return normalized


def tokenize_v7_5_text(text: Any) -> list[str]:
    """Tokenize exactly as specified: lowercase, strip, then whitespace split."""
    return normalize_v7_5_text(text).split()


def load_v7_5_vocabulary(
    vocabulary_path: str = "ai_core/semantic_pair_transformer_v7_5_vocabulary.json",
) -> dict[str, Any]:
    """Read and strictly validate the V7.5 vocabulary without loading a model."""
    path = resolve_project_path(vocabulary_path)
    data = read_json_file(path)
    if not isinstance(data, Mapping):
        raise ValueError("Vocabulary root must be a JSON object.")

    required = {"id_to_token", "token_to_id", "version", "vocabulary_size"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"Vocabulary fields missing: {sorted(missing)}")

    if data["version"] != H4_EXPECTED_VOCABULARY_VERSION:
        raise ValueError(
            f"Expected vocabulary version {H4_EXPECTED_VOCABULARY_VERSION!r}; "
            f"found {data['version']!r}."
        )
    if type(data["vocabulary_size"]) is not int or data["vocabulary_size"] != 154:
        raise ValueError("V7.5 vocabulary_size must be integer 154.")

    id_to_token = data["id_to_token"]
    token_to_id = data["token_to_id"]
    if not isinstance(id_to_token, Mapping) or not isinstance(token_to_id, Mapping):
        raise ValueError("Vocabulary maps must be JSON objects.")
    if len(id_to_token) != 154 or len(token_to_id) != 154:
        raise ValueError("V7.5 vocabulary must contain exactly 154 entries.")

    for token_id in range(154):
        token = id_to_token.get(str(token_id))
        if not isinstance(token, str):
            raise ValueError(f"Missing or invalid V7.5 token ID: {token_id}")
        reverse_id = token_to_id.get(token)
        if type(reverse_id) is not int or reverse_id != token_id:
            raise ValueError(f"Vocabulary maps disagree at token ID {token_id}.")

    for token_id, expected_token in H4_REQUIRED_SPECIAL_TOKENS.items():
        actual_token = id_to_token.get(str(token_id))
        if actual_token != expected_token:
            raise ValueError(
                f"Special token mismatch at ID {token_id}: "
                f"expected {expected_token!r}, found {actual_token!r}."
            )
        if token_to_id.get(expected_token) != token_id:
            raise ValueError(f"Special token reverse mapping mismatch: {expected_token}")

    return dict(data)


def audit_v7_5_vocabulary(
    text: Any,
    vocabulary: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit one sentence using exact whitespace tokens and V7.5 token IDs."""
    tokens = tokenize_v7_5_text(text)

    if not isinstance(vocabulary, Mapping):
        raise TypeError("Vocabulary must be a mapping.")
    token_to_id = vocabulary.get("token_to_id")
    if not isinstance(token_to_id, Mapping):
        raise ValueError("Invalid token_to_id vocabulary map.")

    known_tokens = [
        token for token in tokens
        if token in token_to_id
        and token_to_id[token] not in H4_EXCLUDED_SPECIAL_TOKEN_IDS
    ]
    oov_tokens = [
        token for token in tokens
        if token not in token_to_id
        or token_to_id[token] in H4_EXCLUDED_SPECIAL_TOKEN_IDS
    ]
    known_count = len(known_tokens)

    if not oov_tokens:
        status = "IN_VOCABULARY"
    elif not known_count:
        status = "OOV"
    else:
        status = "MIXED"

    return {
        "normalized_text": normalize_v7_5_text(text),
        "tokens": tokens,
        "token_count": len(tokens),
        "known_tokens": known_tokens,
        "known_token_count": known_count,
        "oov_tokens": oov_tokens,
        "oov_count": len(oov_tokens),
        "vocabulary_status": status,
    }


def validate_h4_novelty_vocabulary(
    records: Iterable[Mapping[str, Any]],
    vocabulary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate novelty labels, reviewer evidence, vocabulary and training-source evidence."""
    if vocabulary is None:
        vocabulary = load_v7_5_vocabulary()
    if not isinstance(vocabulary, Mapping):
        raise TypeError("Vocabulary must be a mapping.")
    if not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("Records must be an iterable of record objects.")

    errors: list[str] = []
    entity_novelty_counts = {value: 0 for value in H4_NOVELTY_VALUES}
    relation_novelty_counts = {value: 0 for value in H4_NOVELTY_VALUES}
    vocabulary_counts = {value: 0 for value in H4_VOCABULARY_STATUSES}
    factor_counts: dict[str, int] = {}
    audited_records = []
    record_list = list(records)

    allowed_factors = set(H4_FACTOR_NOVELTY) | {
        "REVERSED", "DIFFERENT_CONTROL"
    }

    def normalize_sentence(value: str) -> str:
        return " ".join(value.casefold().split())

    # Load the eight approved training datasets read-only.
    source_catalog: list[dict[str, Any]] = []
    source_loading_errors: list[str] = []

    for relative_path in H5_TRAINING_SOURCE_PATHS:
        try:
            source_path = resolve_project_path(relative_path)
            source_records = read_jsonl_file(source_path)

            for source_index, source_record in enumerate(source_records):
                source_a, source_b = extract_benchmark_pair(source_record)

                source_catalog.append({
                    "source_path": relative_path,
                    "source_record_index": source_index,
                    "source_record_id": source_record.get(
                        "record_id", source_record.get("id")
                    ),
                    "source_factor": source_record.get("factor"),
                    "sentences": (source_a, source_b),
                })

        except (OSError, ValueError, TypeError, KeyError) as exc:
            message = f"{relative_path}: {exc}"
            source_loading_errors.append(message)
            errors.append(f"H4 training-source loading failed: {message}")

    if len(H5_TRAINING_SOURCE_PATHS) != 8:
        errors.append("H4 expected exactly eight training-source datasets.")

    source_evidence_match_count = 0

    for index, record in enumerate(record_list):
        prefix = f"Record {index}"

        if not isinstance(record, Mapping):
            errors.append(f"{prefix}: record must be an object.")
            continue

        missing = [
            field for field in REQUIRED_H4_FIELDS
            if field not in record
        ]
        if missing:
            errors.append(f"{prefix}: missing H4 fields: {missing}")
            continue

        entity_novelty = record.get("entity_novelty")
        relation_novelty = record.get("relation_novelty")
        pair_status = record.get("vocabulary_status")

        if not isinstance(entity_novelty, str) or entity_novelty not in H4_NOVELTY_VALUES:
            errors.append(
                f"{prefix}: invalid entity_novelty: {entity_novelty!r}"
            )
        else:
            entity_novelty_counts[entity_novelty] += 1

        if not isinstance(relation_novelty, str) or relation_novelty not in H4_NOVELTY_VALUES:
            errors.append(
                f"{prefix}: invalid relation_novelty: {relation_novelty!r}"
            )
        else:
            relation_novelty_counts[relation_novelty] += 1

        if not isinstance(pair_status, str) or pair_status not in H4_VOCABULARY_STATUSES:
            errors.append(
                f"{prefix}: invalid vocabulary_status: {pair_status!r}"
            )

        factor = record.get("factor")
        if not isinstance(factor, str) or factor not in allowed_factors:
            errors.append(
                f"{prefix}: missing or unsupported factor: {factor!r}"
            )
        else:
            factor_counts[factor] = factor_counts.get(factor, 0) + 1
            expected = H4_FACTOR_NOVELTY.get(factor)

            if expected is not None and (
                entity_novelty, relation_novelty
            ) != expected:
                errors.append(
                    f"{prefix}: entity/relation novelty labels do not match "
                    f"factor {factor}."
                )

        # Require independent entity and relation evidence in H3's
        # existing novelty_evidence field.
        novelty_evidence = record.get("novelty_evidence")
        entity_evidence = ""
        relation_evidence = ""

        if not isinstance(novelty_evidence, str):
            errors.append(
                f"{prefix}: novelty_evidence must contain independent "
                "entity and relation evidence sections."
            )
        else:
            evidence_text = novelty_evidence.strip()
            entity_heading = "ENTITY EVIDENCE:"
            relation_heading = "RELATION EVIDENCE:"

            entity_position = evidence_text.casefold().find(
                entity_heading.casefold()
            )
            relation_position = evidence_text.casefold().find(
                relation_heading.casefold()
            )

            if (
                entity_position < 0
                or relation_position < 0
                or entity_position >= relation_position
            ):
                errors.append(
                    f"{prefix}: novelty_evidence must contain "
                    "'ENTITY EVIDENCE:' followed by 'RELATION EVIDENCE:'."
                )
            else:
                entity_start = entity_position + len(entity_heading)
                entity_evidence = evidence_text[
                    entity_start:relation_position
                ].strip()

                relation_start = relation_position + len(relation_heading)
                relation_evidence = evidence_text[relation_start:].strip()

                if not entity_evidence:
                    errors.append(
                        f"{prefix}: independent entity evidence is empty."
                    )
                if not relation_evidence:
                    errors.append(
                        f"{prefix}: independent relation evidence is empty."
                    )

        try:
            sentence_a, sentence_b = extract_benchmark_pair(record)
            audit_a = audit_v7_5_vocabulary(sentence_a, vocabulary)
            audit_b = audit_v7_5_vocabulary(sentence_b, vocabulary)
        except (TypeError, ValueError, KeyError) as exc:
            errors.append(f"{prefix}: vocabulary audit failed: {exc}")
            continue

        total_tokens = audit_a["token_count"] + audit_b["token_count"]
        total_known = (
            audit_a["known_token_count"] + audit_b["known_token_count"]
        )

        if total_known == total_tokens:
            actual_pair_status = "IN_VOCABULARY"
        elif total_known == 0:
            actual_pair_status = "OOV"
        else:
            actual_pair_status = "MIXED"

        if pair_status != actual_pair_status:
            errors.append(
                f"{prefix}: vocabulary_status mismatch; "
                f"record={pair_status!r}, audited={actual_pair_status!r}."
            )

        vocabulary_counts[actual_pair_status] += 1

        # Sentence-level lexical matches are evidence for human review,
        # not automatic semantic novelty decisions.
        candidate_sentences = {
            "sentence_a": sentence_a,
            "sentence_b": sentence_b,
        }

        entity_source_matches = []
        relation_source_matches = []

        for candidate_field, candidate_sentence in candidate_sentences.items():
            normalized_candidate = normalize_sentence(candidate_sentence)

            for source in source_catalog:
                source_path = source["source_path"]

                is_v74_entity_source = (
                    source_path.endswith(
                        "semantic_entity_generalization_v7_4.jsonl"
                    )
                    and source["source_factor"] in {
                        "ENTITY", "ENTITY_DIFFERENT"
                    }
                )

                if is_v74_entity_source:
                    target_matches = entity_source_matches
                    evidence_dimension = "ENTITY_SOURCE"
                elif not source_path.endswith(
                    "semantic_entity_generalization_v7_4.jsonl"
                ):
                    target_matches = relation_source_matches
                    evidence_dimension = "RELATION_SOURCE"
                else:
                    continue

                for source_sentence_index, source_sentence in enumerate(
                    source["sentences"]
                ):
                    if candidate_sentence == source_sentence:
                        evidence_type = "EXACT"
                    elif normalized_candidate == normalize_sentence(
                        source_sentence
                    ):
                        evidence_type = "NORMALIZED"
                    else:
                        continue

                    target_matches.append({
                        "evidence_dimension": evidence_dimension,
                        "candidate_sentence_field": candidate_field,
                        "source_path": source_path,
                        "source_record_id": source["source_record_id"],
                        "source_record_index": source["source_record_index"],
                        "source_sentence_index": source_sentence_index,
                        "source_factor": source["source_factor"],
                        "matched_sentence": source_sentence,
                        "evidence_type": evidence_type,
                        "interpretation": (
                            "Lexical match only; independent semantic "
                            "review is required."
                        ),
                    })

        source_evidence_match_count += (
            len(entity_source_matches) + len(relation_source_matches)
        )

        audited_records.append({
            "record_index": index,
            "record_id": record.get("record_id", record.get("id")),
            "entity_novelty": entity_novelty,
            "relation_novelty": relation_novelty,
            "vocabulary_status": actual_pair_status,
            "combined_token_count": total_tokens,
            "combined_known_token_count": total_known,
            "novelty_evidence_sections": {
                "entity_evidence_present": bool(entity_evidence),
                "relation_evidence_present": bool(relation_evidence),
            },
            "source_evidence": {
                "entity_source_match_count": len(entity_source_matches),
                "relation_source_match_count": len(relation_source_matches),
                "entity_source_matches": entity_source_matches,
                "relation_source_matches": relation_source_matches,
                "automated_novelty_decision": False,
            },
            "audit_a": audit_a,
            "audit_b": audit_b,
        })

    return {
        "passed": not errors,
        "record_count": len(record_list),
        "audited_record_count": len(audited_records),
        "entity_novelty_counts": entity_novelty_counts,
        "relation_novelty_counts": relation_novelty_counts,
        "vocabulary_status_counts": vocabulary_counts,
        "factor_counts": factor_counts,
        "source_dataset_count": len({
            source["source_path"] for source in source_catalog
        }),
        "source_record_count": len(source_catalog),
        "source_loading_errors": source_loading_errors,
        "source_evidence_match_count": source_evidence_match_count,
        "errors": errors,
        "audited_records": audited_records,
    }

# H5: Independent semantic benchmark leakage screening
# ---------------------------------------------------------------------------

H5_TRAINING_SOURCE_PATHS = (
    "learning/dataset/semantic_pairs.jsonl",
    "learning/dataset/paraphrase_pairs.jsonl",
    "learning/dataset/semantic_targeted_v3_pairs.jsonl",
    "learning/dataset/semantic_positive_augmentation_v7_1.jsonl",
    "learning/dataset/semantic_targeted_v7_2_pairs.jsonl",
    "learning/dataset/semantic_entity_generalization_v7_4.jsonl",
    "learning/dataset/semantic_relation_equivalence_v7_5.jsonl",
    "learning/dataset/semantic_expansion_v1_approved.jsonl",
)

H5_PROTECTED_BENCHMARK_PATH = (
    "learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py"
)

H5_SIMILARITY_THRESHOLD = 0.60

H5_REVIEW_DISPOSITIONS = frozenset({
    "CONFIRMED_LEAKAGE",
    "SEMANTIC_OVERLAP",
    "ACCEPTABLE_SIMILARITY",
    "NEEDS_FURTHER_REVIEW",
})


def load_h5_reference_sources() -> dict[str, list[dict[str, Any]]]:
    """Load the eight training sources and protected benchmark without importing it."""
    preflight = run_read_only_preflight()
    if not preflight.get("passed"):
        raise RuntimeError(
            "H5 source loading blocked: project or protected-asset preflight failed."
        )

    sources: dict[str, list[dict[str, Any]]] = {}

    for relative_path in H5_TRAINING_SOURCE_PATHS:
        path = resolve_project_path(relative_path)
        records = read_jsonl_file(path)

        for index, record in enumerate(records):
            try:
                extract_benchmark_pair(record)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid H5 training source {relative_path}, "
                    f"record {index}: {exc}"
                ) from exc

        sources[relative_path] = records

    benchmark_path = resolve_project_path(H5_PROTECTED_BENCHMARK_PATH)
    benchmark_tree = ast.parse(benchmark_path.read_text(encoding="utf-8"))

    benchmark_assignments = []
    for node in benchmark_tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "BENCHMARK"
                for target in node.targets
            ):
                benchmark_assignments.append(node)

    if len(benchmark_assignments) != 1:
        raise ValueError(
            "Protected benchmark must contain exactly one top-level BENCHMARK assignment."
        )

    benchmark_records = ast.literal_eval(benchmark_assignments[0].value)
    if not isinstance(benchmark_records, list):
        raise TypeError("Protected BENCHMARK must be a list.")

    for index, record in enumerate(benchmark_records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Protected benchmark record {index} must be an object.")
        try:
            extract_benchmark_pair(record)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid protected benchmark record {index}: {exc}"
            ) from exc

    sources[H5_PROTECTED_BENCHMARK_PATH] = benchmark_records
    return sources


def _h5_normalize_sentence(value: str) -> str:
    """Normalize case and whitespace while preserving punctuation."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("H5 sentence values must be non-empty strings.")
    return " ".join(value.casefold().split())


def _h5_sentence_similarity(left: str, right: str) -> float:
    """Calculate the approved weighted lexical similarity score."""
    normalized_left = _h5_normalize_sentence(left)
    normalized_right = _h5_normalize_sentence(right)

    sequence_score = SequenceMatcher(
        None,
        normalized_left,
        normalized_right,
        autojunk=False,
    ).ratio()

    left_tokens = set(re.findall(r"\w+|[^\w\s]", normalized_left))
    right_tokens = set(re.findall(r"\w+|[^\w\s]", normalized_right))
    union = left_tokens | right_tokens

    jaccard_score = (
        len(left_tokens & right_tokens) / len(union)
        if union else 1.0
    )

    return 0.60 * sequence_score + 0.40 * jaccard_score


def _h5_compare_pair(
    candidate_pair: tuple[str, str],
    reference_pair: tuple[str, str],
    threshold: float = H5_SIMILARITY_THRESHOLD,
) -> dict[str, Any] | None:
    """Compare direct and reversed orientations; return evidence, not a verdict."""
    candidate_a, candidate_b = candidate_pair
    reference_a, reference_b = reference_pair

    if candidate_a == reference_a and candidate_b == reference_b:
        return {
            "match_type": "EXACT_MATCH",
            "orientation": "DIRECT",
            "similarity_a": 1.0,
            "similarity_b": 1.0,
            "pair_similarity": 1.0,
        }

    if candidate_a == reference_b and candidate_b == reference_a:
        return {
            "match_type": "REVERSED_EXACT_MATCH",
            "orientation": "REVERSED",
            "similarity_a": 1.0,
            "similarity_b": 1.0,
            "pair_similarity": 1.0,
        }

    normalized_candidate = (
        _h5_normalize_sentence(candidate_a),
        _h5_normalize_sentence(candidate_b),
    )
    normalized_reference = (
        _h5_normalize_sentence(reference_a),
        _h5_normalize_sentence(reference_b),
    )

    if normalized_candidate == normalized_reference:
        return {
            "match_type": "NORMALIZED_MATCH",
            "orientation": "DIRECT",
            "similarity_a": 1.0,
            "similarity_b": 1.0,
            "pair_similarity": 1.0,
        }

    if normalized_candidate == normalized_reference[::-1]:
        return {
            "match_type": "REVERSED_NORMALIZED_MATCH",
            "orientation": "REVERSED",
            "similarity_a": 1.0,
            "similarity_b": 1.0,
            "pair_similarity": 1.0,
        }

    direct_a = _h5_sentence_similarity(candidate_a, reference_a)
    direct_b = _h5_sentence_similarity(candidate_b, reference_b)
    reversed_a = _h5_sentence_similarity(candidate_a, reference_b)
    reversed_b = _h5_sentence_similarity(candidate_b, reference_a)

    direct_floor = min(direct_a, direct_b)
    reversed_floor = min(reversed_a, reversed_b)

    if max(direct_floor, reversed_floor) < threshold:
        return None

    if reversed_floor > direct_floor:
        score_a, score_b = reversed_a, reversed_b
        orientation = "REVERSED"
        match_type = "REVERSED_APPROXIMATE_MATCH"
    else:
        score_a, score_b = direct_a, direct_b
        orientation = "DIRECT"
        match_type = "APPROXIMATE_MATCH"

    return {
        "match_type": match_type,
        "orientation": orientation,
        "similarity_a": score_a,
        "similarity_b": score_b,
        "pair_similarity": (score_a + score_b) / 2.0,
    }


def screen_h5_leakage(
    candidate_records: Iterable[Mapping[str, Any]],
    similarity_threshold: float = H5_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Screen proposed records against mandatory training and protected sources.

    All nine reference sources are loaded internally. Caller-supplied reference
    data is not accepted. Every finding remains a human-review candidate.
    """
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not 0.0 <= similarity_threshold <= 1.0
    ):
        raise ValueError("Similarity threshold must be a number between 0 and 1.")

    if (
        not isinstance(candidate_records, Iterable)
        or isinstance(candidate_records, (str, bytes, Mapping))
    ):
        raise TypeError("Candidate records must be an iterable of record objects.")

    candidates = list(candidate_records)
    candidate_pairs: list[tuple[str, str]] = []

    for index, record in enumerate(candidates):
        if not isinstance(record, Mapping):
            raise TypeError(f"Candidate record {index} must be an object.")
        try:
            candidate_pairs.append(extract_benchmark_pair(record))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid candidate record {index}: {exc}") from exc

    # Mandatory sources are always loaded internally; callers cannot bypass them.
    reference_sources = load_h5_reference_sources()

    expected_source_names = set(H5_TRAINING_SOURCE_PATHS) | {
        H5_PROTECTED_BENCHMARK_PATH
    }
    if not isinstance(reference_sources, Mapping):
        raise TypeError("H5 reference loader must return a mapping.")

    if set(reference_sources) != expected_source_names:
        missing = sorted(expected_source_names - set(reference_sources))
        unexpected = sorted(set(reference_sources) - expected_source_names)
        raise RuntimeError(
            f"Mandatory H5 reference source contract failed. "
            f"Missing={missing}; unexpected={unexpected}"
        )

    if len(reference_sources) != 9:
        raise RuntimeError("H5 screening requires exactly nine reference sources.")

    findings: list[dict[str, Any]] = []
    source_record_count = 0

    def add_finding(
        candidate_index: int,
        candidate_record: Mapping[str, Any],
        candidate_pair: tuple[str, str],
        source_name: str,
        reference_index: int,
        reference_record: Mapping[str, Any],
        reference_pair: tuple[str, str],
        comparison: Mapping[str, Any],
    ) -> None:
        findings.append({
            "candidate_index": candidate_index,
            "candidate_id": candidate_record.get("id"),
            "candidate_label": normalize_benchmark_label(candidate_record.get("label")),
            "matched_source": source_name,
            "matched_record_index": reference_index,
            "matched_record_id": reference_record.get("id"),
            "matched_label": normalize_benchmark_label(reference_record.get("label")),
            "candidate_pair": {
                "sentence_a": candidate_pair[0],
                "sentence_b": candidate_pair[1],
            },
            "matched_pair": {
                "sentence_a": reference_pair[0],
                "sentence_b": reference_pair[1],
            },
            **dict(comparison),
            "suggested_disposition": "NEEDS_FURTHER_REVIEW",
            "human_review_required": True,
        })

    for source_name in H5_TRAINING_SOURCE_PATHS + (H5_PROTECTED_BENCHMARK_PATH,):
        source_records_iter = reference_sources[source_name]

        if (
            not isinstance(source_records_iter, Iterable)
            or isinstance(source_records_iter, (str, bytes, Mapping))
        ):
            raise TypeError(f"Reference source {source_name} must contain records.")

        source_records = list(source_records_iter)
        if not source_records:
            raise ValueError(f"Mandatory reference source {source_name} is empty.")

        source_record_count += len(source_records)

        for reference_index, reference_record in enumerate(source_records):
            if not isinstance(reference_record, Mapping):
                raise TypeError(
                    f"Reference {source_name} record {reference_index} must be an object."
                )

            try:
                reference_pair = extract_benchmark_pair(reference_record)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid reference {source_name} record {reference_index}: {exc}"
                ) from exc

            for candidate_index, candidate_record in enumerate(candidates):
                comparison = _h5_compare_pair(
                    candidate_pairs[candidate_index],
                    reference_pair,
                    similarity_threshold,
                )
                if comparison is not None:
                    add_finding(
                        candidate_index,
                        candidate_record,
                        candidate_pairs[candidate_index],
                        source_name,
                        reference_index,
                        reference_record,
                        reference_pair,
                        comparison,
                    )

    # Compare proposed records with one another once per unordered pair.
    for candidate_index in range(len(candidates)):
        for other_index in range(candidate_index + 1, len(candidates)):
            comparison = _h5_compare_pair(
                candidate_pairs[candidate_index],
                candidate_pairs[other_index],
                similarity_threshold,
            )
            if comparison is not None:
                add_finding(
                    candidate_index,
                    candidates[candidate_index],
                    candidate_pairs[candidate_index],
                    "PROPOSED_BENCHMARK",
                    other_index,
                    candidates[other_index],
                    candidate_pairs[other_index],
                    comparison,
                )

    match_counts = dict(Counter(
        finding["match_type"] for finding in findings
    ))
    source_counts = dict(Counter(
        finding["matched_source"] for finding in findings
    ))

    return {
        "screening_completed": True,
        "candidate_record_count": len(candidates),
        "reference_source_count": len(reference_sources),
        "reference_record_count": source_record_count,
        "similarity_threshold": similarity_threshold,
        "finding_count": len(findings),
        "human_review_required_count": len(findings),
        "match_type_counts": match_counts,
        "source_match_counts": source_counts,
        "findings": findings,
        "note": (
            "Screening evidence only. No finding is an automatic leakage verdict. "
            "Human disposition is required."
        ),
    }




def validate_h5_review_decisions(
    decisions: Iterable[Mapping[str, Any]],
    findings: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate human dispositions and require one valid decision per finding."""
    if (
        not isinstance(decisions, Iterable)
        or isinstance(decisions, (str, bytes, Mapping))
    ):
        raise TypeError("H5 decisions must be an iterable of decision objects.")

    if (
        not isinstance(findings, Iterable)
        or isinstance(findings, (str, bytes, Mapping))
    ):
        raise TypeError("H5 findings must be an iterable of finding objects.")

    decision_list = list(decisions)
    finding_list = list(findings)
    errors: list[str] = []

    # Validate finding objects before accepting decisions for their indexes.
    valid_finding_indexes: set[int] = set()
    for index, finding in enumerate(finding_list):
        if not isinstance(finding, Mapping):
            errors.append(f"Finding {index}: finding must be an object.")
        else:
            valid_finding_indexes.add(index)

    # submitted_indexes detects duplicates; reviewed_indexes counts only
    # decisions whose index, disposition, and reviewer notes are all valid.
    submitted_indexes: set[int] = set()
    reviewed_indexes: set[int] = set()
    disposition_counts = {value: 0 for value in H5_REVIEW_DISPOSITIONS}

    for index, decision in enumerate(decision_list):
        prefix = f"Decision {index}"

        if not isinstance(decision, Mapping):
            errors.append(f"{prefix}: decision must be an object.")
            continue

        missing = [
            field for field in ("finding_index", "disposition", "reviewer_notes")
            if field not in decision
        ]
        if missing:
            errors.append(f"{prefix}: missing fields: {missing}")
            continue

        finding_index = decision["finding_index"]
        if (
            isinstance(finding_index, bool)
            or not isinstance(finding_index, int)
            or not 0 <= finding_index < len(finding_list)
        ):
            errors.append(f"{prefix}: invalid finding_index: {finding_index!r}")
            continue

        if finding_index in submitted_indexes:
            errors.append(
                f"{prefix}: duplicate decision for finding {finding_index}."
            )
            continue

        submitted_indexes.add(finding_index)

        if finding_index not in valid_finding_indexes:
            errors.append(
                f"{prefix}: referenced finding {finding_index} is invalid."
            )
            continue

        disposition = decision["disposition"]
        valid_disposition = (
            isinstance(disposition, str)
            and disposition in H5_REVIEW_DISPOSITIONS
        )
        if not valid_disposition:
            errors.append(f"{prefix}: unsupported disposition: {disposition!r}")

        notes = decision["reviewer_notes"]
        valid_notes = isinstance(notes, str) and bool(notes.strip())
        if not valid_notes:
            errors.append(f"{prefix}: reviewer_notes must be non-empty.")

        if valid_disposition and valid_notes:
            reviewed_indexes.add(finding_index)
            disposition_counts[disposition] += 1

    pending_indexes = sorted(
        set(range(len(finding_list))) - reviewed_indexes
    )
    if pending_indexes:
        errors.append(
            f"Missing valid human decisions for finding indexes: {pending_indexes}"
        )

    return {
        "passed": not errors,
        "finding_count": len(finding_list),
        "decision_count": len(decision_list),
        "reviewed_count": len(reviewed_indexes),
        "pending_count": len(pending_indexes),
        "disposition_counts": disposition_counts,
        "errors": errors,
    }

def validate_h6_freeze_readiness(
    records: Iterable[Mapping[str, Any]],
    h5_decisions: Iterable[Mapping[str, Any]],
    vocabulary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate H2-H5 evidence and report freeze readiness without freezing."""

    if not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("H6 records must be an iterable of record objects.")
    if not isinstance(h5_decisions, Iterable) or isinstance(h5_decisions, (str, bytes, Mapping)):
        raise TypeError("H6 H5 decisions must be an iterable of decision objects.")

    record_list = list(records)
    decision_list = list(h5_decisions)

    def capture_validation(call: Any) -> dict[str, Any]:
        try:
            result = call()
            if not isinstance(result, Mapping):
                return {
                    "passed": False,
                    "errors": ["Validator returned a non-mapping result."],
                }
            return dict(result)
        except Exception as exc:
            return {
                "passed": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
            }

    preflight = capture_validation(run_read_only_preflight)
    h2 = capture_validation(lambda: validate_h2_allocation(record_list))
    h3 = capture_validation(
        lambda: validate_h3_review_records(record_list, require_all_approved=True)
    )
    h4 = capture_validation(
        lambda: validate_h4_novelty_vocabulary(record_list, vocabulary)
    )

    prerequisites_passed = all(
        result.get("passed") is True
        for result in (preflight, h2, h3, h4)
    )

    if prerequisites_passed:
        screening = capture_validation(lambda: screen_h5_leakage(record_list))
    else:
        screening = {
            "screening_completed": False,
            "finding_count": 0,
            "findings": [],
            "errors": [
                "H5 screening skipped because one or more prerequisite gates failed."
            ],
        }

    findings = screening.get("findings", [])
    screening_passed = (
        screening.get("screening_completed") is True
        and screening.get("reference_source_count") == 9
        and screening.get("candidate_record_count") == len(record_list)
        and isinstance(findings, list)
        and screening.get("finding_count") == len(findings)
    )

    if screening_passed:
        h5_review = capture_validation(
            lambda: validate_h5_review_decisions(decision_list, findings)
        )
    else:
        h5_review = {
            "passed": False,
            "errors": ["H5 human review could not run because screening did not complete."],
        }

    confirmed_leakage_count = sum(
        1
        for decision in decision_list
        if isinstance(decision, Mapping)
        and decision.get("disposition") == "CONFIRMED_LEAKAGE"
    )

    # Unresolved findings must block freeze readiness.
    unresolved_finding_count = sum(
        1
        for decision in decision_list
        if isinstance(decision, Mapping)
        and decision.get("disposition") == "NEEDS_FURTHER_REVIEW"
    )

    gates = {
        "H6_1_PREFLIGHT": {
            "passed": preflight.get("passed") is True,
            "result": preflight,
        },
        "H6_2_H2_ALLOCATION": {
            "passed": h2.get("passed") is True,
            "result": h2,
        },
        "H6_3_H3_APPROVAL": {
            "passed": h3.get("passed") is True and h3.get("all_approved") is True,
            "result": h3,
        },
        "H6_4_H4_NOVELTY_VOCABULARY": {
            "passed": h4.get("passed") is True,
            "result": h4,
        },
        "H6_5_H5_SCREENING": {
            "passed": screening_passed,
            "result": screening,
        },
        "H6_6_H5_HUMAN_REVIEW": {
            "passed": h5_review.get("passed") is True,
            "result": h5_review,
        },
        "H6_7_NO_CONFIRMED_LEAKAGE": {
            "passed": confirmed_leakage_count == 0,
            "confirmed_leakage_count": confirmed_leakage_count,
        },
        "H6_8_NO_UNRESOLVED_FINDINGS": {
            "passed": unresolved_finding_count == 0,
            "unresolved_finding_count": unresolved_finding_count,
        },
    }

    all_gates_passed = all(gate["passed"] for gate in gates.values())
    final_state = "FREEZE_READY" if all_gates_passed else "BLOCKED"

    errors = []
    for gate_name, gate in gates.items():
        if gate["passed"]:
            continue
        result = gate.get("result", {})
        gate_errors = result.get("errors", [])
        if gate_errors:
            errors.extend(f"{gate_name}: {error}" for error in gate_errors)
        else:
            errors.append(f"{gate_name}: validation gate failed.")

    return {
        "workflow_version": WORKFLOW_VERSION,
        "validation_completed": True,
        "record_count": len(record_list),
        "state": final_state,
        "state_history": ["VALIDATION_COMPLETE", final_state],
        "freeze_performed": False,
        "gates": gates,
        "confirmed_leakage_count": confirmed_leakage_count,
        "unresolved_finding_count": unresolved_finding_count,
        "errors": errors,
    }
