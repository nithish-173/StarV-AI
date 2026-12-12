"""Stage 5/6 two-layer span invariant validator (Layer 1 complete + Layer 2 counting)."""

from __future__ import annotations

from ..contracts import CanonicalToken, RawFragment, SourceSpan, ValidationStatus


def validate_complete_reconstruction(
    source: str, complete_spans: tuple[RawFragment, ...]
) -> tuple[ValidationStatus, list[str]]:
    """Verify complete_spans are contiguous, ordered, and reconstruct source verbatim."""
    errors: list[str] = []
    if source == "":
        return (ValidationStatus.PASS, []) if not complete_spans else (ValidationStatus.FAIL, ["Non-empty spans on empty source"])

    expected_cursor = 0
    for idx, frag in enumerate(complete_spans):
        if frag.start != expected_cursor:
            errors.append(
                f"Fragment[{idx}] gap/overlap: expected start {expected_cursor}, got {frag.start}..{frag.end}"
            )
            break
        if frag.end <= frag.start or frag.end > len(source):
            errors.append(f"Fragment[{idx}] invalid bounds {frag.start}..{frag.end} for len={len(source)}")
            break
        if source[frag.start : frag.end] != frag.text:
            errors.append(
                f"Fragment[{idx}] text mismatch at {frag.start}..{frag.end}: "
                f"{source[frag.start : frag.end]!r} != {frag.text!r}"
            )
            break
        expected_cursor = frag.end

    if not errors and expected_cursor != len(source):
        errors.append(f"Incomplete reconstruction coverage: ended at {expected_cursor}, expected {len(source)}")

    if not errors and "".join(f.text for f in complete_spans) != source:
        errors.append("Reconstructed concatenation does not equal exact input source")

    return (ValidationStatus.FAIL, errors) if errors else (ValidationStatus.PASS, [])


def validate_filtered_tokens(
    source: str, canonical_tokens: tuple[CanonicalToken, ...]
) -> tuple[ValidationStatus, list[str]]:
    """Verify filtered canonical tokens have valid, ordered, non-overlapping source spans."""
    errors: list[str] = []
    prev_end = 0
    src_len = len(source)

    for idx, tok in enumerate(canonical_tokens):
        if not tok.fragment_spans:
            errors.append(f"CanonicalToken[{idx}] {tok.text!r} missing fragment_spans")
            break
        if not (0 <= tok.start < tok.end <= src_len):
            errors.append(f"CanonicalToken[{idx}] bounds out of range: {tok.start}..{tok.end} (len={src_len})")
            break
        if tok.start < prev_end:
            errors.append(f"CanonicalToken[{idx}] overlaps previous token end {prev_end} > {tok.start}")
            break
        frag_prev = tok.start
        reconstructed_pieces: list[str] = []
        for sp in tok.fragment_spans:
            if not (tok.start <= sp.start < sp.end <= tok.end) or sp.start < frag_prev:
                errors.append(f"CanonicalToken[{idx}] invalid fragment span {sp} inside {tok.start}..{tok.end}")
                break
            reconstructed_pieces.append(source[sp.start : sp.end])
            frag_prev = sp.end
        if errors:
            break
        # Note: for coalesced multi-fragment tokens (like CPython PEP 701 f-string escaped braces `{{`->`{`),
        # tok.text holds the exact contiguous slice source[tok.start:tok.end] unless skipped-brace fragment mapping applies.
        if len(tok.fragment_spans) == 1 and tok.fragment_spans[0].start == tok.start and tok.fragment_spans[0].end == tok.end:
            if source[tok.start : tok.end] != tok.text:
                errors.append(
                    f"CanonicalToken[{idx}] source slice mismatch: {source[tok.start : tok.end]!r} != {tok.text!r}"
                )
                break
        prev_end = tok.end

    return (ValidationStatus.FAIL, errors) if errors else (ValidationStatus.PASS, [])


def validate_code_prose_disjointness(
    canonical_tokens: tuple[CanonicalToken, ...],
    prose_spans: tuple[SourceSpan, ...],
) -> tuple[ValidationStatus, list[str]]:
    """Verify zero character overlap between eligible code tokens and prose spans."""
    if not canonical_tokens or not prose_spans:
        return ValidationStatus.PASS, []

    code_ranges = [(t.start, t.end) for t in canonical_tokens]
    prose_ranges = [(p.start, p.end) for p in prose_spans]
    for cs, ce in code_ranges:
        for ps, pe in prose_ranges:
            if cs < pe and ps < ce:
                return ValidationStatus.FAIL, [
                    f"Code/Prose span overlap detected: code({cs}..{ce}) vs prose({ps}..{pe})"
                ]
    return ValidationStatus.PASS, []
