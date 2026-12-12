import re


class RelevanceEngine:

    STOP_WORDS = {
        "what",
        "is",
        "are",
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "for",
        "how",
        "why",
        "does",
        "do",
        "can",
        "tell",
        "me",
        "about",
        "explain"
    }

    MIN_CONFIDENCE = 0.45

    def normalize(self, text):

        text = str(text).lower()

        text = re.sub(
            r"[^a-z0-9\u0b80-\u0bff+#.\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    def tokenize(self, text):

        text = self.normalize(text)

        words = text.split()

        return [
            word
            for word in words
            if word not in self.STOP_WORDS
        ]

    def score(self, query, result):

        query_tokens = set(
            self.tokenize(query)
        )

        if not query_tokens:
            return 0.0

        name = result.get(
            "name",
            ""
        )

        description = result.get(
            "description",
            ""
        )

        examples = result.get(
            "examples",
            []
        )

        if not isinstance(examples, list):
            examples = [str(examples)]

        content = " ".join(
            [
                str(name),
                str(description),
                " ".join(
                    str(example)
                    for example in examples
                )
            ]
        )

        content_tokens = set(
            self.tokenize(content)
        )

        if not content_tokens:
            return 0.0

        matched = (
            query_tokens &
            content_tokens
        )

        overlap_score = (
            len(matched) /
            len(query_tokens)
        )

        name_tokens = set(
            self.tokenize(name)
        )

        name_matches = (
            query_tokens &
            name_tokens
        )

        name_score = 0.0

        if name_matches:
            name_score = (
                len(name_matches) /
                len(query_tokens)
            )

        score = (
            overlap_score * 0.7
            +
            name_score * 0.3
        )

        return round(
            min(score, 1.0),
            3
        )

    def rank(self, query, results):

        ranked = []

        for result in results:

            score = self.score(
                query,
                result
            )

            item = dict(result)

            item["relevance_score"] = score

            ranked.append(item)

        ranked.sort(
            key=lambda item:
                item["relevance_score"],
            reverse=True
        )

        return ranked

    def get_best(self, query, results):

        ranked = self.rank(
            query,
            results
        )

        if not ranked:
            return None

        best = ranked[0]

        if (
            best["relevance_score"]
            < self.MIN_CONFIDENCE
        ):
            return None

        return best