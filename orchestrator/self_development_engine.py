import ast
from pathlib import Path


class SelfDevelopmentEngine:
    """
    Phase 1: Read-only Personal-AI project inspection and planning.

    This module does not:
    - Create, edit, overwrite or delete project files.
    - Execute inspected Python code.
    - Run model training.
    - Modify permissions or security settings.
    """

    EXCLUDED_DIRECTORIES = {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "backups",
        "phase1_backup",
    }

    PROTECTED_EXACT_PATHS = {
        "ai_core/semantic_pair_transformer_v7_5.pt",
        "ai_core/semantic_pair_transformer_v7_5_vocabulary.json",
        "learning/evaluation/evaluation_benchmark.py",
        "learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py",
        "test_v75_readonly_compatibility.py",
        "test_v75_tokenizer_compatibility.py",
        "verify_v75_checkpoint_v1.py",
    }

    def __init__(self, project_root=None):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[1]

        self.project_root = Path(project_root).resolve()

        if not self.project_root.is_dir():
            raise ValueError("Personal-AI project root does not exist.")

    def _safe_path(self, relative_path):
        requested = Path(relative_path)

        if requested.is_absolute():
            target = requested.resolve()
        else:
            target = (self.project_root / requested).resolve()

        try:
            target.relative_to(self.project_root)
        except ValueError:
            raise PermissionError(
                "Inspection denied: path is outside Personal-AI."
            )

        return target

    def _is_protected(self, relative_path):
        normalized = relative_path.replace("\\", "/")
        path = Path(normalized)

        if normalized in self.PROTECTED_EXACT_PATHS or path.name == ".env":
            return True

        if normalized.startswith(
            ("learning/dataset/", "learning/evaluation/", "data/", "memory/", "logs/")
        ):
            return True

        if path.parts and path.parts[0] == "ai_core":
            if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
                return True

            if (
                ("vocabulary" in path.name.lower() or "tokenizer" in path.name.lower())
                and path.suffix.lower() == ".json"
            ):
                return True

        if path.name.startswith("test_v75"):
            return True

        if path.name.startswith("verify_v75"):
            return True

        return False

    def _extract_python_metadata(self, file_path):
        try:
            source = file_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file_path))

            imports = set()
            definitions = []

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for item in node.names:
                        imports.add(item.name)

                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.add(node.module)

                elif isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                ):
                    definitions.append({
                        "type": type(node).__name__,
                        "name": node.name,
                        "line": node.lineno,
                    })

            return {
                "syntax_valid": True,
                "imports": sorted(imports),
                "definitions": sorted(
                    definitions,
                    key=lambda item: item["line"],
                ),
                "error": None,
            }

        except SyntaxError as error:
            return {
                "syntax_valid": False,
                "imports": [],
                "definitions": [],
                "error": (
                    f"Line {error.lineno}: {error.msg}"
                ),
            }

        except (OSError, UnicodeError) as error:
            return {
                "syntax_valid": False,
                "imports": [],
                "definitions": [],
                "error": str(error),
            }

    def inspect_project(self, max_files=1000):
        if type(max_files) is not int or max_files < 1:
            raise ValueError("max_files must be a positive integer.")

        python_files = []
        protected_files = []
        errors = []
        inspected_count = 0

        for file_path in self.project_root.rglob("*"):
            if any(
                part in self.EXCLUDED_DIRECTORIES
                for part in file_path.parts
            ):
                continue

            if file_path.is_symlink() or not file_path.is_file():
                continue

            relative_path = file_path.relative_to(
                self.project_root
            ).as_posix()

            if self._is_protected(relative_path):
                protected_files.append(relative_path)

            if file_path.suffix.lower() != ".py":
                continue

            if inspected_count >= max_files:
                break

            metadata = self._extract_python_metadata(file_path)

            record = {
                "path": relative_path,
                "protected": self._is_protected(relative_path),
                "size_bytes": file_path.stat().st_size,
                **metadata,
            }

            python_files.append(record)
            inspected_count += 1

            if not metadata["syntax_valid"]:
                errors.append({
                    "path": relative_path,
                    "error": metadata["error"],
                })

        return {
            "status": "inspection_complete",
            "mode": "read_only",
            "project_root": str(self.project_root),
            "python_files_inspected": inspected_count,
            "file_limit": max_files,
            "python_files": python_files,
            "protected_files_found": sorted(set(protected_files)),
            "syntax_errors": errors,
            "limitations": [
                "Static inspection only.",
                "Python code was not executed.",
                "Runtime behavior was not verified.",
                "Dependencies were not installed or modified.",
                "No project files were changed.",
            ],
        }

    @staticmethod
    def _module_name_for_path(relative_path):
        normalized = relative_path.replace("\\", "/")
        if not normalized.endswith(".py"):
            return None
        stem = normalized[:-3]
        if stem.endswith("/__init__"):
            stem = stem[:-9]
        return stem.replace("/", ".")

    def analyze_impact(self, target_files, inspection=None):
        """Identify Python modules that import any requested target module."""
        if inspection is None:
            inspection = self.inspect_project()

        python_files = inspection.get("python_files", [])
        impact = {}

        for raw_path in target_files or []:
            normalized = raw_path.replace("\\", "/")
            module_name = self._module_name_for_path(normalized)
            dependents = []
            if module_name:
                short_name = module_name.rsplit(".", 1)[-1]
                for rec in python_files:
                    rec_path = rec.get("path")
                    if not rec_path or rec_path == normalized:
                        continue
                    imports = rec.get("imports", [])
                    if any(
                        imp == module_name
                        or imp.startswith(module_name + ".")
                        or imp == short_name
                        for imp in imports
                    ):
                        dependents.append(rec_path)
            impact[normalized] = {
                "module": module_name,
                "downstream_dependents": sorted(dependents),
            }

        return impact

    def create_plan(self, request, target_files=None):
        if not isinstance(request, str) or not request.strip():
            raise ValueError("A non-empty development request is required.")

        if target_files is None:
            target_files = []

        if not isinstance(target_files, (list, tuple)):
            raise ValueError("target_files must be a list or tuple.")

        inspected_targets = []
        blocked_targets = []

        for relative_path in target_files:
            if not isinstance(relative_path, str):
                raise ValueError("Every target path must be a string.")

            target = self._safe_path(relative_path)

            normalized = target.relative_to(
                self.project_root
            ).as_posix()

            if self._is_protected(normalized):
                blocked_targets.append(normalized)
            else:
                inspected_targets.append({
                    "path": normalized,
                    "exists": target.is_file(),
                })

        inspection = self.inspect_project()
        impact = self.analyze_impact(
            [item["path"] for item in inspected_targets],
            inspection=inspection,
        )

        if blocked_targets:
            return {
                "status": "blocked",
                "version": "2.0",
                "request": request.strip(),
                "blocked_targets": blocked_targets,
                "message": (
                    "The requested targets include protected files."
                ),
                "changes_applied": False,
            }

        return {
            "status": "draft_needs_review",
            "version": "2.0",
            "request": request.strip(),
            "project_root": str(self.project_root),
            "inspection_summary": {
                "python_files_inspected": (
                    inspection["python_files_inspected"]
                ),
                "syntax_errors_found": len(
                    inspection["syntax_errors"]
                ),
                "protected_files_found": len(
                    inspection["protected_files_found"]
                ),
            },
            "target_files": inspected_targets,
            "impact_analysis": impact,
            "proposed_steps": [
                "Analyze the requested feature and its requirements.",
                "Identify the existing modules and downstream dependents.",
                "Review dependencies and existing integration points.",
                "Prepare a cryptographically fingerprinted change-set.",
                "Validate proposed paths against protected-file rules.",
                "Present the implementation plan for owner approval and verified backup.",
            ],
            "approval_required": True,
            "changes_applied": False,
            "training_performed": False,
            "execution_performed": False,
        }
