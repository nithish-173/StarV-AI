# Semantic Augmentation V1 — Ground-Truth Evidence Notes

Status: PRELIMINARY_EXTERNAL_EVIDENCE_ONLY
Training approved: NO
Independent ground truth verified: NO
Training performed: NO

## Purpose

Record external educational references relevant to the four original candidate pairs.
These notes are preliminary evidence, not an independent reviewer declaration.
Do not change approval flags based on this file alone.

## Pair 1 — CPU / processor

Sentence A: The processor executes instructions.
Sentence B: The CPU executes instructions.
Proposed label: SAME

Reference:
OpenStax, Introduction to Computer Science, 5.1 Computer Systems Organization
https://openstax.org/books/introduction-computer-science/pages/5-1-computer-systems-organization

Relevant point: The reference describes processor as another name for CPU and describes the processor as executing program instructions.

Preliminary assessment: The reference supports SAME in this stated context.
Independent reviewer decision: PENDING
Reviewer rationale and verification: PENDING

## Pair 2 — Main memory / RAM

Sentence A: Main memory temporarily stores data.
Sentence B: RAM temporarily stores data.
Proposed label: SAME

Reference:
OpenStax, Introduction to Computer Science, 5.1 Computer Systems Organization
https://openstax.org/books/introduction-computer-science/pages/5-1-computer-systems-organization

Relevant point: The reference describes main memory as random access memory (RAM) and explains its temporary storage role while a computer runs.

Preliminary assessment: The reference supports SAME in this stated context.
Independent reviewer decision: PENDING
Reviewer rationale and verification: PENDING

## Pair 3 — Manages / controls

Sentence A: The operating system manages hardware resources.
Sentence B: The operating system controls hardware resources.
Proposed label: SAME

Reference:
OpenStax, Introduction to Computer Science, 6.1 What Is an Operating System?
https://openstax.org/books/introduction-computer-science/pages/6-1-what-is-an-operating-system

Relevant point: The reference describes the operating system as managing and controlling hardware/software interconnection and mediating access to hardware resources.

Caveat: Similar overall function does not prove the verbs are interchangeable in every context. The exact pair needs explicit semantic review.

Preliminary assessment: CONTEXT-SENSITIVE; do not automatically accept SAME.
Independent reviewer decision: PENDING
Reviewer rationale and verification: PENDING

## Pair 4 — Display / keyboard

Sentence A: The display presents visual information.
Sentence B: The keyboard accepts user input.
Proposed label: DIFFERENT

Reference:
Khan Academy, Input & output devices
https://www.khanacademy.org/computing/in-class-10-ict/x1b74b08f1e25aa38%3Acomputer-and-its-components/x1b74b08f1e25aa38%3Ahardware-and-software/a/input-output-devices

Additional reference:
OpenStax, Introduction to Computer Science, 6.1 What Is an Operating System?
https://openstax.org/books/introduction-computer-science/pages/6-1-what-is-an-operating-system

Relevant point: A keyboard is an input device; a monitor/display presents output.

Preliminary assessment: The references support DIFFERENT for the intended input/output function distinction.
Independent reviewer decision: PENDING
Reviewer rationale and verification: PENDING

## Hard-negative candidate: manual_hard_negative_001

Candidate pair:
- A: The display presents visual information.
- B: The keyboard accepts user input.
- Proposed relation: DIFFERENT
- Preliminary evidence: Khan Academy's input/output-device material describes the keyboard as an input device; the cited OpenStax operating-system material provides broader computer-system context but does not by itself establish this exact pair's ground truth.
- Source: https://www.khanacademy.org/computing/in-class-10-ict/x1b74b08f1e25aa38%3Acomputer-and-its-components/x1b74b08f1e25aa38%3Ahardware-and-software/a/input-output-devices
- Review status: PRELIMINARY_EXTERNAL_EVIDENCE_ONLY; independent reviewer decision pending.

This source supports the keyboard/input distinction. It is not, by itself, a complete independent verification of the full display-versus-keyboard sentence pair.

## Reversed-pair consistency checks

The three reversed pairs are derived checks, not additional independent examples.
Verify that swapping sentence order preserves each intended label.

manual_cpu_synonym_001_reversed: PENDING
manual_ram_synonym_001_reversed: PENDING
manual_os_narrowed_001_reversed: PENDING

## Independent reviewer declaration

Reviewer identity/role: PENDING
Review date: PENDING
Independent decisions for all four original pairs: PENDING
Evidence and rationale recorded for every decision: PENDING
Reversed-pair consistency checked: PENDING
Conflicts or limitations: PENDING
Final recommendation (ACCEPT / REVISE / REJECT): PENDING

## Gate status

This evidence note does not establish independent verification.
Keep independent_ground_truth_verified=false and training_approved=false until the required independent review is completed and validated.

