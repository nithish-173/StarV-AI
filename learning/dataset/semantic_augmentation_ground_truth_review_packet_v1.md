# Semantic Augmentation V1 — Independent Ground-Truth Review

## Purpose
Independently verify the semantic-equivalence labels before considering training approval.

## Current status
- Training approved: NO
- Independent ground truth verified: NO
- Existing review method: language and computer-science context review
- External ground-truth evaluation: NOT PERFORMED
- All current labels remain provisional.

## Reviewer instructions
1. Assess each original pair independently, without relying on the existing proposed label.
2. Decide whether SAME means equivalent meaning in the stated context, not merely related topics.
3. Decide whether DIFFERENT is justified by the statements' meanings.
4. Record a rationale and confidence for each decision.
5. Cite an independent reference or explain the verification method.
6. Treat reversed pairs as consistency checks, not independent examples.
7. Do not approve training solely because this packet was prepared.

## Original candidate A — CPU / processor
Sentence A: The processor executes instructions.
Sentence B: The CPU executes instructions.
Proposed label: SAME
Question: Are the statements equivalent in this context?
Independent decision: ____________________
Rationale and source/evidence: ____________________

## Original candidate B — main memory / RAM
Sentence A: Main memory temporarily stores data.
Sentence B: RAM temporarily stores data.
Proposed label: SAME
Question: Is the terminology equivalent in this context?
Independent decision: ____________________
Rationale and source/evidence: ____________________

## Original candidate C — manages / controls
Sentence A: The operating system manages hardware resources.
Sentence B: The operating system controls hardware resources.
Proposed label: SAME
Question: Do the verbs preserve the same meaning in this context?
Independent decision: ____________________
Rationale and source/evidence: ____________________

## Original candidate D — display / keyboard
Sentence A: The display presents visual information.
Sentence B: The keyboard accepts user input.
Proposed label: DIFFERENT
Question: Are these statements semantically different for the intended classification task?
Independent decision: ____________________
Rationale and source/evidence: ____________________

## Reversed-pair consistency checks
- manual_cpu_synonym_001_reversed derives from manual_cpu_synonym_001.
- manual_ram_synonym_001_reversed derives from manual_ram_synonym_001.
- manual_os_narrowed_001_reversed derives from manual_os_narrowed_001.

Verify that sentence order does not change each pair's label. These are derived checks, not additional independent ground-truth examples.

## Reviewer declaration
Reviewer identity/role: ____________________
Review date: ____________________
Sources or verification method: ____________________
Conflicts or limitations: ____________________
Final recommendation: ACCEPT / REVISE / REJECT

This packet is a review aid, not evidence that independent verification has already occurred.