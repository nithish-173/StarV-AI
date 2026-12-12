from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RootCause:
    category: str
    confidence: str
    reason: str
    evidence: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class RootCauseAnalyzer:
    """
    Classifies execution/verification failures into actionable categories.

    Categories:
        PERMISSION
        SECURITY
        MISSING_FILE
        INVALID_PATH
        DEPENDENCY
        CODE_ERROR
        TOOL_FAILURE
        VERIFICATION_FAILURE
        UNKNOWN
    """

    PERMISSION = "PERMISSION"
    SECURITY = "SECURITY"
    MISSING_FILE = "MISSING_FILE"
    INVALID_PATH = "INVALID_PATH"
    DEPENDENCY = "DEPENDENCY"
    CODE_ERROR = "CODE_ERROR"
    TOOL_FAILURE = "TOOL_FAILURE"
    VERIFICATION_FAILURE = "VERIFICATION_FAILURE"
    UNKNOWN = "UNKNOWN"

    def analyze(self, execution_result=None, verification_result=None):
        evidence = self._collect_evidence(
            execution_result,
            verification_result,
        )

        for item in evidence:
            cause = self._classify(item)
            if cause is not None:
                return cause

        return RootCause(
            category=self.UNKNOWN,
            confidence="low",
            reason="No known root-cause pattern was detected.",
            evidence=evidence,
        )

    def analyze_all(self, execution_result=None, verification_result=None):
        evidence = self._collect_evidence(
            execution_result,
            verification_result,
        )

        causes: List[RootCause] = []

        for item in evidence:
            cause = self._classify(item)
            if cause is not None:
                causes.append(cause)

        if not causes:
            causes.append(
                RootCause(
                    category=self.UNKNOWN,
                    confidence="low",
                    reason="No known root-cause pattern was detected.",
                    evidence=evidence,
                )
            )

        return causes

    def _collect_evidence(self, execution_result, verification_result):
        evidence = []

        values = []

        if isinstance(execution_result, list):
            values.extend(execution_result)
        else:
            values.append(execution_result)

        if isinstance(verification_result, list):
            values.extend(verification_result)
        else:
            values.append(verification_result)

        for value in values:
            if value is None:
                continue

            if isinstance(value, dict):
                text_parts = []

                for key in (
                    "status",
                    "reason",
                    "message",
                    "error",
                    "details",
                    "exception",
                    "stderr",
                    "stdout",
                ):
                    if key in value:
                        text_parts.append(str(value[key]))

                evidence.append({
                    "raw": value,
                    "text": " ".join(text_parts).lower(),
                })
            else:
                evidence.append({
                    "raw": value,
                    "text": str(value).lower(),
                })

        return evidence

    def _classify(self, item):
        text = item["text"]
        raw = item["raw"]

        if (
            "security permission denied" in text
            or "security denied" in text
        ):
            return RootCause(
                category=self.SECURITY,
                confidence="high",
                reason="The action was blocked by a security control.",
                evidence=raw,
            )

        if (
            "permission denied" in text
            or "not allowed" in text
            or "access denied" in text
        ):
            return RootCause(
                category=self.PERMISSION,
                confidence="high",
                reason="The action was blocked by a permission control.",
                evidence=raw,
            )

        if (
            "no such file" in text
            or "file not found" in text
            or "cannot find the file" in text
            or "module not found" in text
        ):
            return RootCause(
                category=self.MISSING_FILE,
                confidence="high",
                reason="A required file or module could not be found.",
                evidence=raw,
            )

        if (
            "invalid path" in text
            or "path does not exist" in text
            or "incorrect path" in text
            or "path not found" in text
        ):
            return RootCause(
                category=self.INVALID_PATH,
                confidence="high",
                reason="The supplied path appears to be invalid.",
                evidence=raw,
            )

        if (
            "no module named" in text
            or "modulenotfounderror" in text
            or "dependency" in text
            or "package is not installed" in text
            or "package not found" in text
        ):
            return RootCause(
                category=self.DEPENDENCY,
                confidence="high",
                reason="A required software dependency appears to be unavailable.",
                evidence=raw,
            )

        if (
            "syntaxerror" in text
            or "nameerror" in text
            or "typeerror" in text
            or "attributeerror" in text
            or "indentationerror" in text
            or "code error" in text
        ):
            return RootCause(
                category=self.CODE_ERROR,
                confidence="high",
                reason="The execution result contains a likely code-level error.",
                evidence=raw,
            )

        if (
            "tool failure" in text
            or "tool error" in text
            or "subprocess" in text
            or "timeout" in text
            or "timed out" in text
        ):
            return RootCause(
                category=self.TOOL_FAILURE,
                confidence="medium",
                reason="The underlying execution tool appears to have failed.",
                evidence=raw,
            )

        if (
            "verification failed" in text
            or "verification_failure" in text
            or (
                isinstance(raw, dict)
                and raw.get("verified") is False
            )
        ):
            return RootCause(
                category=self.VERIFICATION_FAILURE,
                confidence="medium",
                reason="Execution completed but the verification condition was not satisfied.",
                evidence=raw,
            )

        return None
