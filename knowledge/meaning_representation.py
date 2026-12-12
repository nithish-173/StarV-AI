import re


class MeaningRepresentation:

    STOP_WORDS = {
        "a", "an", "the",
        "is", "are", "was", "were",
        "be", "been", "being",
        "and", "or", "but",
        "to", "of", "in", "on",
        "at", "for", "from",
        "with", "by",
        "this", "that", "these", "those",
        "it", "they", "them",
        "can", "could", "may", "might",
        "will", "would",
        "do", "does", "did"
    }

    ACTION_PHRASES = {
        "carry out": "execute",
        "carries out": "execute",
        "carried out": "execute",

        "perform": "perform",
        "performs": "perform",
        "performed": "perform",

        "execute": "execute",
        "executes": "execute",
        "executed": "execute",

        "run": "run",
        "runs": "run",
        "ran": "run",

        "process": "process",
        "processes": "process",
        "processed": "process",

        "store": "store",
        "stores": "store",

        "manage": "manage",
        "manages": "manage",

        "provide": "provide",
        "provides": "provide",

        "create": "create",
        "creates": "create",

        "use": "use",
        "uses": "use",

        "access": "access",
        "accesses": "access",

        "connect": "connect",
        "connects": "connect",

        "send": "send",
        "sends": "send",

        "receive": "receive",
        "receives": "receive",

        "contain": "contain",
        "contains": "contain",

        "support": "support",
        "supports": "support",

        "control": "control",
        "controls": "control"
    }

    def __init__(self):
        self.last_representation = None

    # =========================================================
    # NORMALIZATION
    # =========================================================

    def normalize(self, text):

        text = text.lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # =========================================================
    # TOKENIZATION
    # =========================================================

    def tokenize(self, text):

        return self.normalize(text).split()

    # =========================================================
    # ACTION PHRASES
    # =========================================================

    def extract_action_phrases(self, tokens):

        actions = []

        i = 0

        while i < len(tokens):

            # ---------------------------------------------
            # TWO-WORD ACTION PHRASES
            # ---------------------------------------------

            if i + 1 < len(tokens):

                phrase = (
                    tokens[i]
                    + " "
                    + tokens[i + 1]
                )

                if phrase in self.ACTION_PHRASES:

                    actions.append({
                        "text": phrase,
                        "normalized": self.ACTION_PHRASES[phrase],
                        "start": i,
                        "end": i + 1
                    })

                    i += 2

                    continue

            # ---------------------------------------------
            # SINGLE-WORD ACTION
            # ---------------------------------------------

            token = tokens[i]

            if token in self.ACTION_PHRASES:

                actions.append({
                    "text": token,
                    "normalized": self.ACTION_PHRASES[token],
                    "start": i,
                    "end": i
                })

            i += 1

        return actions

    # =========================================================
    # CONCEPT EXTRACTION
    # =========================================================

    def extract_concepts(
        self,
        tokens,
        action_items
    ):

        concepts = []

        action_positions = set()

        # ---------------------------------------------
        # Mark action positions
        # ---------------------------------------------

        for action in action_items:

            for position in range(
                action["start"],
                action["end"] + 1
            ):

                action_positions.add(position)

        # ---------------------------------------------
        # Extract remaining meaningful words
        # ---------------------------------------------

        for index, token in enumerate(tokens):

            if index in action_positions:
                continue

            if token in self.STOP_WORDS:
                continue

            if token not in concepts:
                concepts.append(token)

        return concepts

    # =========================================================
    # CLAUSE EXTRACTION
    # =========================================================

    def extract_clauses(self, tokens):

        clauses = []

        current = []

        start_index = 0

        for index, token in enumerate(tokens):

            if token in {"and", "or", "but"}:

                if current:

                    clauses.append({
                        "tokens": current,
                        "start": start_index,
                        "end": index - 1
                    })

                current = []

                start_index = index + 1

            else:

                current.append(token)

        # ---------------------------------------------
        # Add final clause
        # ---------------------------------------------

        if current:

            clauses.append({
                "tokens": current,
                "start": start_index,
                "end": len(tokens) - 1
            })

        return clauses

    # =========================================================
    # FIND SUBJECT INSIDE CLAUSE
    # =========================================================

    def find_subject(
        self,
        tokens,
        clause_start,
        action_start
    ):

        # Search backwards from the action
        # only inside the current clause.

        for index in range(
            action_start - 1,
            clause_start - 1,
            -1
        ):

            token = tokens[index]

            if token in self.STOP_WORDS:
                continue

            if token in self.ACTION_PHRASES:
                continue

            return token

        return None

    # =========================================================
    # FIND OBJECTS
    # =========================================================

    def find_objects(
        self,
        tokens,
        action,
        clause_end
    ):

        objects = []

        start = action["end"] + 1

        end = clause_end + 1

        for index in range(start, end):

            token = tokens[index]

            # Ignore stop words
            if token in self.STOP_WORDS:
                continue

            # Ignore action words
            if token in self.ACTION_PHRASES:
                continue

            objects.append(token)

        return objects

    # =========================================================
    # RELATIONSHIP EXTRACTION
    # =========================================================

    def build_relationships(
        self,
        tokens,
        action_items
    ):

        relationships = []

        # -----------------------------------------------------
        # IMPORTANT:
        # Stores the subject from the previous clause.
        #
        # Example:
        #
        # processor executes instructions
        # and performs calculations
        #
        # Second clause does not explicitly say "processor".
        # Therefore we carry the subject forward.
        # -----------------------------------------------------

        previous_subject = None

        clauses = self.extract_clauses(tokens)

        # -----------------------------------------------------
        # Process every clause
        # -----------------------------------------------------

        for clause in clauses:

            clause_start = clause["start"]

            clause_end = clause["end"]

            # ---------------------------------------------
            # Find actions belonging to this clause
            # ---------------------------------------------

            clause_actions = []

            for action in action_items:

                if (
                    action["start"] >= clause_start
                    and
                    action["end"] <= clause_end
                ):

                    clause_actions.append(action)

            # ---------------------------------------------
            # Process actions
            # ---------------------------------------------

            for action in clause_actions:

                # -----------------------------------------
                # First try to find subject inside
                # current clause.
                # -----------------------------------------

                subject = self.find_subject(
                    tokens,
                    clause_start,
                    action["start"]
                )

                # -----------------------------------------
                # If no explicit subject exists,
                # inherit previous subject.
                # -----------------------------------------

                if subject is None:

                    subject = previous_subject

                # -----------------------------------------
                # Find objects
                # -----------------------------------------

                objects = self.find_objects(
                    tokens,
                    action,
                    clause_end
                )

                # -----------------------------------------
                # Store relationship
                # -----------------------------------------

                relationships.append({
                    "subject": subject,
                    "action": action["normalized"],
                    "action_text": action["text"],
                    "objects": objects
                })

                # -----------------------------------------
                # Update previous subject
                #
                # Only update when we actually found one.
                # -----------------------------------------

                if subject is not None:

                    previous_subject = subject

        return relationships

    # =========================================================
    # MAIN REPRESENTATION
    # =========================================================

    def represent(self, text):

        # ---------------------------------------------
        # Normalize
        # ---------------------------------------------

        normalized = self.normalize(text)

        # ---------------------------------------------
        # Tokenize
        # ---------------------------------------------

        tokens = normalized.split()

        # ---------------------------------------------
        # Extract actions
        # ---------------------------------------------

        action_items = (
            self.extract_action_phrases(
                tokens
            )
        )

        # ---------------------------------------------
        # Extract concepts
        # ---------------------------------------------

        concepts = self.extract_concepts(
            tokens,
            action_items
        )

        # ---------------------------------------------
        # Extract relationships
        # ---------------------------------------------

        relationships = self.build_relationships(
            tokens,
            action_items
        )

        # ---------------------------------------------
        # Build final representation
        # ---------------------------------------------

        representation = {

            "original_text": text,

            "normalized_text": normalized,

            "tokens": tokens,

            "concepts": concepts,

            "entities": [],

            "actions": [
                action["normalized"]
                for action in action_items
            ],

            "action_phrases": action_items,

            "relationships": relationships
        }

        # ---------------------------------------------
        # Save latest representation
        # ---------------------------------------------

        self.last_representation = representation

        return representation

    # =========================================================
    # LAST REPRESENTATION
    # =========================================================

    def get_last_representation(self):

        return self.last_representation