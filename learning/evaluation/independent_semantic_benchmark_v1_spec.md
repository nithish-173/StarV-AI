# Independent Semantic Benchmark V1 – Specification

## 1. Purpose

Create an independently authored evaluation benchmark for assessing semantic-pair classification and generalization.

The benchmark is intended to provide a stronger evaluation set than the existing 48-record controlled-factor benchmark, whose leakage audit identified limited exact overlap and possible near-duplicate concerns.

This specification defines the approved structure and quality protocol. It does not contain benchmark examples and does not authorize training or inference.

## 2. Approved Scope

- Benchmark version: Independent Semantic Benchmark V1
- Total planned records: 144
- Categories: 6
- Factors: 8
- Records per category-factor cell: 3
- Categories: CPU, DISPLAY, RAM, KEYBOARD, SSD, OS
- Labels: 1 = SAME; 0 = DIFFERENT
- Authoring status: NOT STARTED
- Review status: NOT STARTED
- Benchmark status: NOT CREATED
- Training approval: NOT GRANTED
- Training performed: NO

Calculation:

6 categories x 8 factors x 3 records = 144 records.

## 3. Categories

1. CPU
2. DISPLAY
3. RAM
4. KEYBOARD
5. SSD
6. OS

Each category must contain exactly 24 records: three records for each of the eight factors.

## 4. Factors

### Novelty classification

Entity novelty and relation novelty are classified independently.

Allowed values:

- KNOWN: Familiar concept and familiar expression.
- UNSEEN_EXPRESSION: The underlying concept is familiar, but its expression is not observed in the training corpora.
- UNSEEN_CONCEPT: The underlying concept or relation type itself is not observed in the training corpora.

Novelty must be verified against all eight training datasets. Unfamiliar wording alone does not prove an unseen concept.

### Six general factors

Each general record must match exactly one of these combinations:

| Factor | Entity novelty | Relation novelty |
|---|---|---|
| KNOWN_BASELINE | KNOWN | KNOWN |
| UNSEEN_ENTITY | UNSEEN_CONCEPT | KNOWN |
| UNSEEN_RELATION | KNOWN | UNSEEN_CONCEPT |
| SEEN_ENTITY_UNSEEN_RELATION | KNOWN | UNSEEN_EXPRESSION |
| UNSEEN_ENTITY_SEEN_RELATION | UNSEEN_EXPRESSION | KNOWN |
| BOTH_UNSEEN | UNSEEN_CONCEPT | UNSEEN_CONCEPT |

### Two dedicated special factors

- REVERSED: Sentence order is reversed while preserving the SAME label. This is a dedicated factor and takes precedence over the six general factor assignments.
- DIFFERENT_CONTROL: Deliberately non-equivalent propositions. This is a dedicated factor and takes precedence over the six general factor assignments.

For special-factor records, entity and relation novelty metadata must still be independently assessed and recorded. The special factor assignment does not remove the requirement to verify novelty.

### Exclusive assignment rule

Every record must belong to exactly one factor.

- First determine whether the record qualifies for REVERSED or DIFFERENT_CONTROL.
- If it qualifies for either special factor, assign that special factor.
- Otherwise, assign exactly one of the six general factors using the novelty combination table.
- Reject records that do not fit exactly one approved assignment.
- Do not count a record in more than one factor cell.

The authoring and review process must verify this rule for every record.
## 5. Record Distribution

### Overall factor distribution

Each of the six general factors has 18 records:

- KNOWN_BASELINE: 9 SAME, 9 DIFFERENT
- UNSEEN_ENTITY: 9 SAME, 9 DIFFERENT
- UNSEEN_RELATION: 9 SAME, 9 DIFFERENT
- SEEN_ENTITY_UNSEEN_RELATION: 9 SAME, 9 DIFFERENT
- UNSEEN_ENTITY_SEEN_RELATION: 9 SAME, 9 DIFFERENT
- BOTH_UNSEEN: 9 SAME, 9 DIFFERENT

Special factors:

- REVERSED: 18 SAME, 0 DIFFERENT
- DIFFERENT_CONTROL: 0 SAME, 18 DIFFERENT

### Category-factor allocation matrix

Each cell shows SAME / DIFFERENT record counts. Every cell contains exactly three records.

| Category | KNOWN_BASELINE | UNSEEN_ENTITY | UNSEEN_RELATION | SEEN_ENTITY_UNSEEN_RELATION | UNSEEN_ENTITY_SEEN_RELATION | BOTH_UNSEEN | REVERSED | DIFFERENT_CONTROL |
|---|---|---|---|---|---|---|---|---|
| CPU | 2/1 | 2/1 | 2/1 | 1/2 | 1/2 | 1/2 | 3/0 | 0/3 |
| DISPLAY | 1/2 | 2/1 | 2/1 | 2/1 | 1/2 | 1/2 | 3/0 | 0/3 |
| RAM | 1/2 | 1/2 | 2/1 | 2/1 | 2/1 | 1/2 | 3/0 | 0/3 |
| KEYBOARD | 1/2 | 1/2 | 1/2 | 2/1 | 2/1 | 2/1 | 3/0 | 0/3 |
| SSD | 2/1 | 1/2 | 1/2 | 1/2 | 2/1 | 2/1 | 3/0 | 0/3 |
| OS | 2/1 | 2/1 | 1/2 | 1/2 | 1/2 | 2/1 | 3/0 | 0/3 |
| **Factor total** | **9/9** | **9/9** | **9/9** | **9/9** | **9/9** | **9/9** | **18/0** | **0/18** |

### Category-level totals

Each category contains:

- 24 records.
- 12 SAME records.
- 12 DIFFERENT records.
- 3 records in each of the eight factor cells.

### Overall totals

- SAME: 72
- DIFFERENT: 72
- Total: 144

### Allocation validation requirements

Before benchmark freeze, verify:

1. Exactly six categories and eight factors.
2. Exactly three records in every category-factor cell.
3. Exactly 24 records in every category.
4. Exactly 12 SAME and 12 DIFFERENT records per category.
5. Every general factor has 9 SAME and 9 DIFFERENT records.
6. REVERSED has 18 SAME and 0 DIFFERENT records.
7. DIFFERENT_CONTROL has 0 SAME and 18 DIFFERENT records.
8. Overall totals are 72 SAME, 72 DIFFERENT, and 144 records.

The allocation matrix defines planned counts, not actual benchmark records. It does not authorize example generation, training, or inference.
## 6. Record Metadata Schema

Each record must contain:

    {
      "id": "independent_001",
      "category": "CPU",
      "factor": "KNOWN_BASELINE",
      "sentence_a": "Example proposition A",
      "sentence_b": "Example proposition B",
      "label": 1,
      "entity_novelty": "KNOWN",
      "relation_novelty": "KNOWN",
      "vocabulary_status": "IN_VOCABULARY",
      "provenance": "INDEPENDENTLY_AUTHORED",
      "review_status": "PENDING"
    }

Allowed metadata values:

- entity_novelty: KNOWN, UNSEEN_EXPRESSION, or UNSEEN_CONCEPT
- relation_novelty: KNOWN, UNSEEN_EXPRESSION, or UNSEEN_CONCEPT
- vocabulary_status: IN_VOCABULARY, OOV, or MIXED
- provenance: INDEPENDENTLY_AUTHORED
- review_status: PENDING, APPROVED, or REJECTED
- label: 1 for SAME; 0 for DIFFERENT

Factor assignment must follow Section 4. Each record must have exactly one factor. For REVERSED and DIFFERENT_CONTROL records, novelty metadata must still be independently verified.

The final authoring protocol may add audit metadata if needed, without weakening these required fields.

### Additional Review Audit Metadata

In addition to the required record metadata fields, preserve the following audit metadata for every authored record:

- author_id: Identifies the individual who authored the record.
- reviewer_id: Identifies the independent reviewer.
- review_timestamp: Records when the review decision was made.
- review_notes: Records the review rationale, including relevant validation findings.

The author and reviewer must be different individuals. The reviewer must independently assess the record rather than relying solely on the author's proposed label or metadata.

The existing review_status field remains the authoritative review state:

- PENDING: Review has not been completed.
- APPROVED: Independent review passed.
- REJECTED: Review failed.

Audit metadata must be traceable and must not replace or weaken any required metadata field.
## 7. Independent Authoring Protocol

- Author examples from the approved written specifications.
- Do not copy existing benchmark sentence pairs.
- Do not directly reuse training sentence pairs.
- Avoid merely paraphrasing existing examples.
- Keep a record of authorship and review provenance.
- Where practical, authors should not view old benchmark pair texts or training examples while drafting.
- Do not claim independence solely because wording is different.

## 8. Training-Corpus Novelty Verification

Compare proposed examples against all eight training datasets:

1. semantic_pairs.jsonl
2. paraphrase_pairs.jsonl
3. semantic_targeted_v3_pairs.jsonl
4. semantic_positive_augmentation_v7_1.jsonl
5. semantic_targeted_v7_2_pairs.jsonl
6. semantic_entity_generalization_v7_4.jsonl
7. semantic_relation_equivalence_v7_5.jsonl
8. semantic_expansion_v1_approved.jsonl

Verification must include:

- Exact sentence-pair matching.
- Reversed-pair matching.
- Normalized pair matching.
- Lexical similarity screening.
- Semantic similarity screening.
- Human review of suspected conceptual overlap.

Similarity thresholds are screening aids, not proof of leakage or independence. Record the screening method and review outcome.

Entity novelty and relation novelty must be assessed separately. Do not infer semantic novelty merely from unfamiliar wording.

## 9. Vocabulary Coverage

Vocabulary coverage is independent of semantic novelty.

Use the protected V7.5 vocabulary file and the exact tokenization
procedure implemented by the V7.5 evaluation tokenizer:

- Convert each sentence to lowercase.
- Apply strip() to remove leading and trailing whitespace.
- Split using whitespace with split().
- Check every resulting sentence token against the V7.5 token_to_id mapping.

Assign exactly one pair-level vocabulary status using the combined
tokens from Sentence A and Sentence B:

- IN_VOCABULARY: Every sentence token in both sentences exists in
  the V7.5 token_to_id mapping.
- OOV: No sentence token in either sentence exists in the V7.5
  token_to_id mapping.
- MIXED: At least one sentence token exists in the mapping and at
  least one sentence token does not exist in the mapping.

Apply this check to all authored sentence tokens before model
sequence truncation. Do not count the encoder-added special tokens
(<BOS>, <SEP>, <EOS>) or padding tokens as sentence vocabulary.
Punctuation attached to a token remains part of that token because
the V7.5 tokenizer uses whitespace splitting only.

Report semantic generalization and vocabulary coverage separately.
Do not interpret OOV performance as standalone proof of semantic
generalization.

The protected V7.5 vocabulary file must remain unchanged.

## 10. Label Quality and Independent Review

Label definitions:

- 1 = SAME meaning.
- 0 = DIFFERENT meaning.

Review requirements:

- Check actual proposition meaning, not keyword overlap.
- Reject ambiguous or underspecified pairs.
- Check category and factor assignment.
- Check entity and relation novelty claims.
- Check vocabulary status.
- Verify that REVERSED records preserve the SAME label.
- Verify that DIFFERENT_CONTROL records are genuinely non-equivalent.

Two-stage process:

1. Author proposes the record, label, and metadata.
2. Reviewer independently checks the record and either approves or rejects it.

A record must not enter the frozen benchmark without reviewer approval.

## 11. Duplicate and Leakage Screening

Screen proposed records against:

- All other records in this benchmark.
- The existing protected 48-record benchmark.
- All eight training datasets.
- Direct and reversed sentence pairs.
- Exact, normalized, lexical, and semantic near-duplicates.

### Similarity Screening Method

Similarity screening identifies potential overlap candidates. It does not automatically establish semantic leakage, duplicate meaning, or label conflict.

Before comparison:

- Apply casefold() to each sentence.
- Normalize whitespace by splitting and joining with a single space.

For each sentence comparison, calculate:

- Sequence similarity using SequenceMatcher(None, a, b).ratio().
- Token-set Jaccard similarity using the intersection size divided by the union size of whitespace-separated token sets.

The combined score is:

Similarity = (0.60 x SequenceMatcher) + (0.40 x Jaccard)

If both token sets are empty, the Jaccard score is 1.0, consistent with the historical Step 10D implementation.

### Candidate Threshold and Orientations

Retain the historical Step 10D screening threshold of 0.60.

A candidate pair qualifies when both sentence-level comparisons independently score greater than or equal to 0.60.

Check both orientations:

- DIRECT: benchmark Sentence A against training Sentence A, and benchmark Sentence B against training Sentence B.
- REVERSED: benchmark Sentence A against training Sentence B, and benchmark Sentence B against training Sentence A.

A candidate is recorded if either orientation satisfies both sentence-level thresholds.

### Candidate Review Procedure

Every flagged candidate must undergo human review. Review:

1. Exact and normalized pair matches.
2. Direct and reversed pair alignment.
3. Lexical similarity and shared wording.
4. Conceptual and semantic similarity.
5. Entity novelty and relation novelty independently.
6. Whether the candidate reproduces the underlying meaning of a training example or merely shares common vocabulary.
7. Whether the benchmark and training labels are consistent with the actual relationship between the sentences.

Record the review outcome as confirmed overlap, legitimate semantic similarity, ambiguous, or requiring further review.

### Interpretation and Limitations

- The 0.60 threshold reproduces the historical Step 10D screening method. It is not a universally validated semantic-leakage threshold.
- A high similarity score alone does not prove semantic leakage, benchmark contamination, or label conflict.
- A different-label alignment is a review candidate, not an automatic label-conflict finding.
- A low similarity score does not guarantee semantic independence.
- Entity and relation novelty must not be inferred from lexical similarity alone.
- Human review is mandatory for suspected conceptual overlap.

### Audit Record and Safety

Record the screening method, threshold, orientation, both sentence-level scores, training source, training record identifier, benchmark identifier, and review outcome.

Screening must remain read-only. It must not automatically remove, rewrite, relabel, or transfer benchmark records into training datasets.

No benchmark record may be frozen or approved solely because it passes automatic similarity screening.

## 12. Freeze Criteria

A record is eligible for inclusion only when all checks pass:

- Authoring completed.
- Label independently reviewed.
- Category verified.
- Factor assignment verified.
- Entity novelty checked.
- Relation novelty checked.
- Vocabulary status checked.
- Training overlap screened.
- Existing benchmark overlap screened.
- Duplicate screening passed.
- Reviewer approval recorded.

The benchmark can be frozen only after all 144 records pass review and all distribution constraints are validated.

### Final Validation and Freeze Readiness

Before freezing the independent benchmark, perform the following validation checks against the actual authored records.

#### 1. Record Integrity

- Exactly 144 records must exist.
- Every record must have a unique, non-empty ID.
- Every record must contain all required metadata fields.
- No unexpected categories, factors, labels, or metadata values are permitted.
- Every category-factor combination must contain exactly three records.

#### 2. Metadata Consistency

- Each factor assignment must comply with the approved Section 4 mapping.
- Labels must comply with the approved SAME and DIFFERENT definitions.
- Vocabulary status must comply with Section 9.
- Entity novelty and relation novelty must be independently verified.
- Special-factor metadata must be reviewed independently.

#### 3. Review Completion

- Every record must have review_status = APPROVED.
- No PENDING or REJECTED record may enter the frozen benchmark.
- The author and independent reviewer must be different individuals.
- Reviewer approval and review provenance must be recorded.
- Every flagged similarity candidate must have a documented review outcome.

### Unresolved Similarity Candidate Freeze Rule

A benchmark must not be frozen while any flagged similarity candidate remains ambiguous or requires further review.

Every flagged candidate must receive a documented final disposition before freeze approval.

Candidates with unresolved overlap, ambiguity, or incomplete review must remain excluded from freeze readiness until the concern is resolved and the review outcome is recorded.

#### 4. Final Distribution Validation

Recalculate all category, factor, and label counts from the actual records. Verify every allocation requirement in Section 5. The planned allocation matrix alone is not sufficient evidence of successful validation.

#### 5. Freeze Integrity

Before declaring the benchmark frozen:

- Confirm all record-level and benchmark-level validation checks pass.
- Confirm all review requirements are complete.
- Record the benchmark version and freeze date.
- Calculate and preserve the final benchmark SHA256 fingerprint.
- Preserve the validation report and approval record.
- Verify protected artifact fingerprints remain unchanged.

If any required check fails, the benchmark must remain unfrozen until the issue is resolved and validation is repeated.

Freezing the benchmark does not authorize model training, inference, checkpoint modification, or champion promotion.

## 13. Evaluation and Reporting

When separately authorized, report:

- Overall accuracy.
- SAME and DIFFERENT performance.
- Per-category accuracy.
- Per-factor accuracy.
- In-vocabulary and OOV performance.
- Error examples and confusion patterns.
- Screening and review limitations.

Evaluate model candidates against the same frozen benchmark under consistent conditions.

V7.5 remains the official champion unless a candidate demonstrates a meaningful and independently verified improvement. A benchmark result alone does not authorize promotion.

## 14. Protection and Separation Rules

The new benchmark must remain separate from all training datasets.

Never automatically add benchmark records to training data.

Protected artifacts include:

- Existing 48-record benchmark.
- All eight existing training datasets.
- V7.5 checkpoint.
- V7.5 vocabulary.
- Existing evaluation reports.

Before and after any separately authorized benchmark creation, verify protected-file SHA256 fingerprints.

No protected artifact may be overwritten or modified as part of this specification task.

## 15. Explicit Non-Authorization

This specification does not authorize:

- Generating the 144 benchmark examples.
- Modifying existing datasets.
- Modifying the existing benchmark.
- Modifying vocabularies or checkpoints.
- Running training.
- Running inference.
- Promoting a new champion.

Each such activity requires its own explicit approval.

## 16. Current Status

- Similarity screening method and candidate-review procedure: APPROVED
- Final validation and freeze-readiness requirements: APPROVED
- Author/reviewer audit metadata requirements: APPROVED
- Unresolved similarity candidate freeze rule: APPROVED

- Blueprint: APPROVED
- Authoring and review protocol: APPROVED
- Specification document: COMPLETE
- Factor assignment clarification: APPROVED
- Benchmark records generated: NO
- Benchmark frozen: NO
- Training performed: NO