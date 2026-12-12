from knowledge.meaning_representation import MeaningRepresentation


class SemanticComparator:

    def __init__(self):
        self.representation_engine = MeaningRepresentation()

    # =========================================================
    # CONCEPT COMPARISON
    # =========================================================

    def compare_concepts(self, concepts_a, concepts_b):

        if not concepts_a or not concepts_b:
            return 0.0

        set_a = set(concepts_a)
        set_b = set(concepts_b)

        common = set_a.intersection(set_b)

        union = set_a.union(set_b)

        if not union:
            return 0.0

        return len(common) / len(union)

    # =========================================================
    # ACTION COMPARISON
    # =========================================================

    def compare_actions(self, actions_a, actions_b):

        if not actions_a or not actions_b:
            return 0.0

        set_a = set(actions_a)
        set_b = set(actions_b)

        common = set_a.intersection(set_b)

        union = set_a.union(set_b)

        if not union:
            return 0.0

        return len(common) / len(union)

    # =========================================================
    # OBJECT SIMILARITY
    # =========================================================

    def object_similarity(
        self,
        objects_a,
        objects_b
    ):

        if not objects_a or not objects_b:
            return 0.0

        set_a = set(objects_a)
        set_b = set(objects_b)

        common = set_a.intersection(set_b)

        union = set_a.union(set_b)

        if not union:
            return 0.0

        return len(common) / len(union)

    # =========================================================
    # RELATIONSHIP COMPARISON
    # =========================================================

    def compare_relationships(
        self,
        relationships_a,
        relationships_b
    ):

        if not relationships_a or not relationships_b:
            return 0.0

        scores = []

        for relation_a in relationships_a:

            best_score = 0.0

            for relation_b in relationships_b:

                score = 0.0

                # -----------------------------------------
                # ACTION
                # -----------------------------------------

                if (
                    relation_a.get("action")
                    ==
                    relation_b.get("action")
                ):
                    score += 0.40

                # -----------------------------------------
                # SUBJECT
                # -----------------------------------------

                subject_a = relation_a.get("subject")
                subject_b = relation_b.get("subject")

                if (
                    subject_a is not None
                    and subject_b is not None
                    and subject_a == subject_b
                ):
                    score += 0.25

                # -----------------------------------------
                # OBJECTS
                # -----------------------------------------

                object_score = self.object_similarity(
                    relation_a.get("objects", []),
                    relation_b.get("objects", [])
                )

                score += object_score * 0.35

                best_score = max(
                    best_score,
                    score
                )

            scores.append(best_score)

        if not scores:
            return 0.0

        return sum(scores) / len(scores)

    # =========================================================
    # STRUCTURAL SIMILARITY
    # =========================================================

    def structural_similarity(
        self,
        representation_a,
        representation_b
    ):

        relationships_a = representation_a.get(
            "relationships",
            []
        )

        relationships_b = representation_b.get(
            "relationships",
            []
        )

        if not relationships_a or not relationships_b:
            return 0.0

        count_difference = abs(
            len(relationships_a)
            -
            len(relationships_b)
        )

        max_count = max(
            len(relationships_a),
            len(relationships_b)
        )

        count_score = 1.0 - (
            count_difference / max_count
        )

        relationship_score = self.compare_relationships(
            relationships_a,
            relationships_b
        )

        return (
            count_score * 0.30
            +
            relationship_score * 0.70
        )

    # =========================================================
    # MAIN COMPARISON
    # =========================================================

    def compare(self, text_a, text_b):

        representation_a = (
            self.representation_engine.represent(
                text_a
            )
        )

        representation_b = (
            self.representation_engine.represent(
                text_b
            )
        )

        # ---------------------------------------------
        # Concept similarity
        # ---------------------------------------------

        concept_score = self.compare_concepts(
            representation_a.get("concepts", []),
            representation_b.get("concepts", [])
        )

        # ---------------------------------------------
        # Action similarity
        # ---------------------------------------------

        action_score = self.compare_actions(
            representation_a.get("actions", []),
            representation_b.get("actions", [])
        )

        # ---------------------------------------------
        # Relationship similarity
        # ---------------------------------------------

        relationship_score = self.compare_relationships(
            representation_a.get("relationships", []),
            representation_b.get("relationships", [])
        )

        # ---------------------------------------------
        # Structural similarity
        # ---------------------------------------------

        structural_score = self.structural_similarity(
            representation_a,
            representation_b
        )

        # ---------------------------------------------
        # Final similarity
        # ---------------------------------------------

        similarity = (
            concept_score * 0.20
            +
            action_score * 0.20
            +
            relationship_score * 0.40
            +
            structural_score * 0.20
        )

        similarity = round(
            similarity,
            3
        )

        # ---------------------------------------------
        # Meaning decision
        # ---------------------------------------------

        same_meaning = similarity >= 0.50

        return {

            "same_meaning": same_meaning,

            "similarity": similarity,

            "concept_score": round(
                concept_score,
                3
            ),

            "action_score": round(
                action_score,
                3
            ),

            "relationship_score": round(
                relationship_score,
                3
            ),

            "structural_score": round(
                structural_score,
                3
            ),

            "representation_a": representation_a,

            "representation_b": representation_b
        }