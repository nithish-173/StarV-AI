from agent.command_parser import CommandParser
from agent.verifier import ActionVerifier
from agent.task_runner import TaskRunner
from agent.build_approval import BuildApproval
from security.security_manager import SecurityManager

from tools.application_executor import ApplicationExecutor
from tools.computer_control import ComputerControl
from tools.file_manager import FileManager
from tools.project_builder import ProjectBuilder
from tools.project_type_detector import ProjectTypeDetector


class PersonalAIAgent:

    def __init__(self, ai, permission_manager):

        self.ai = ai
        self.permission_manager = permission_manager
        self.security_manager = SecurityManager()

        self.parser = CommandParser()
        self.verifier = ActionVerifier()

        self.executor = ApplicationExecutor()
        self.computer = ComputerControl()

        self.files = FileManager()

        self.project_builder = ProjectBuilder(
            self.files
        )

        self.type_detector = ProjectTypeDetector()

        self.task_runner = TaskRunner()

        # =====================================================
        # BUILD APPROVAL
        # =====================================================

        self.build_approval = BuildApproval()

    # =========================================================
    # UNDERSTAND
    # =========================================================

    def understand(self, command):

        return self.parser.parse(
            command
        )

    # =========================================================
    # PLAN
    # =========================================================

    def plan(self, command):

        parsed = self.parser.parse(
            command
        )

        intent = parsed["intent"]

        # =====================================================
        # OPEN AND TYPE
        # =====================================================

        if intent == "open_and_type":

            return [
                {
                    "step": 1,
                    "action": "open_application",
                    "application": parsed["application"]
                },
                {
                    "step": 2,
                    "action": "wait",
                    "seconds": 2
                },
                {
                    "step": 3,
                    "action": "type_text",
                    "text": parsed["text"]
                }
            ]

        # =====================================================
        # OPEN APPLICATION
        # =====================================================

        if intent == "open_application":

            return [
                {
                    "step": 1,
                    "action": "open_application",
                    "application": parsed["application"]
                }
            ]

        # =====================================================
        # TYPE TEXT
        # =====================================================

        if intent == "type_text":

            return [
                {
                    "step": 1,
                    "action": "type_text",
                    "text": parsed["text"]
                }
            ]

        # =====================================================
        # PRESS KEY
        # =====================================================

        if intent == "press_key":

            return [
                {
                    "step": 1,
                    "action": "press_key",
                    "key": parsed["key"]
                }
            ]

        # =====================================================
        # CREATE PROJECT
        # =====================================================

        if intent == "create_project":

            detected_type = self.type_detector.detect(
                command
            )

            project_type = detected_type["type"]

            return [
                {
                    "step": 1,
                    "action": "create_project",
                    "name": parsed["name"],
                    "type": project_type
                }
            ]

        # =====================================================
        # CREATE FOLDER
        # =====================================================

        if intent == "create_folder":

            return [
                {
                    "step": 1,
                    "action": "create_folder",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # CREATE FILE
        # =====================================================

        if intent == "create_file":

            return [
                {
                    "step": 1,
                    "action": "create_file",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # WRITE FILE
        # =====================================================

        if intent == "write_file":

            return [
                {
                    "step": 1,
                    "action": "write_file",
                    "path": parsed["path"],
                    "content": parsed["content"]
                }
            ]

        # =====================================================
        # READ FILE
        # =====================================================

        if intent == "read_file":

            return [
                {
                    "step": 1,
                    "action": "read_file",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # RUN PYTHON
        # =====================================================

        if intent == "run_python":

            return [
                {
                    "step": 1,
                    "action": "run_python",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # UNKNOWN
        # =====================================================

        return [
            {
                "step": 1,
                "action": "understand",
                "command": command
            }
        ]

    # =========================================================
    # BUILD APPROVAL
    # =========================================================

    def request_build_approval(self):

        return self.build_approval.request_approval()

    def approve_build(self):

        return self.build_approval.approve()

    def reject_build(self):

        return self.build_approval.reject()

    def request_build_changes(self, changes):

        return self.build_approval.request_changes(
            changes
        )

    def can_build(self):

        return self.build_approval.can_build()

    def get_build_status(self):

        return self.build_approval.get_status()

    # =========================================================
    # CHECK PERMISSIONS
    # =========================================================

    def check_permissions(self, plan):

        for step in plan:

            action = step["action"]

            # =================================================
            # OPEN APPLICATION
            # =================================================

            if action == "open_application":

                if not self.security_manager.is_enabled(
                    "external_application_access"
                ):
                    return {
                        "allowed": False,
                        "reason": (
                            "Security permission denied for "
                            "External Application Access"
                        )
                    }

                application = step["application"]

                if not self.permission_manager.is_allowed(
                    application
                ):
                    return {
                        "allowed": False,
                        "reason": (
                            f"Permission denied for {application}"
                        )
                    }

            # =================================================
            # COMPUTER CONTROL
            # =================================================

            elif action in {
                "type_text",
                "press_key"
            }:

                if not self.permission_manager.is_allowed(
                    "Computer Control"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Computer Control"
                        )
                    }

            # =================================================
            # CREATE PROJECT
            # =================================================

            elif action == "create_project":

                if not self.security_manager.is_enabled("file_access"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for File Access"
                    }

                if not self.permission_manager.is_allowed(
                    "Create Projects"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Create Projects"
                        )
                    }

            # =================================================
            # CREATE FOLDER
            # =================================================

            elif action == "create_folder":

                if not self.security_manager.is_enabled("file_access"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for File Access"
                    }

                if not self.permission_manager.is_allowed(
                    "Create Folders"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Create Folders"
                        )
                    }

            # =================================================
            # CREATE FILE
            # =================================================

            elif action == "create_file":

                if not self.security_manager.is_enabled("file_access"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for File Access"
                    }

                if not self.permission_manager.is_allowed(
                    "Create Files"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Create Files"
                        )
                    }

            # =================================================
            # WRITE FILE
            # =================================================

            elif action == "write_file":

                if not self.security_manager.is_enabled("file_access"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for File Access"
                    }

                if not self.permission_manager.is_allowed(
                    "Write Files"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Write Files"
                        )
                    }

            # =================================================
            # READ FILE
            # =================================================

            elif action == "read_file":

                if not self.security_manager.is_enabled("file_access"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for File Access"
                    }

                if not self.permission_manager.is_allowed(
                    "Read Files"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Read Files"
                        )
                    }

            # =================================================
            # RUN PYTHON
            # =================================================

            elif action == "run_python":

                if not self.security_manager.is_enabled("code_execution"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for Code Execution"
                    }

                if not self.permission_manager.is_allowed(
                    "Code Execution"
                ):

                    return {
                        "allowed": False,
                        "reason": (
                            "Permission denied for "
                            "Code Execution"
                        )
                    }

        return {
            "allowed": True,
            "reason": "All required permissions granted"
        }

    # =========================================================
    # EXECUTE
    # =========================================================

    def execute(self, plan):

        # -----------------------------------------------------
        # Permission Check
        # -----------------------------------------------------

        permission_check = self.check_permissions(
            plan
        )

        if not permission_check["allowed"]:

            return [
                {
                    "status": "blocked",
                    "reason": permission_check["reason"]
                }
            ]

        # -----------------------------------------------------
        # Build Approval Check
        # -----------------------------------------------------

        contains_project_creation = any(
            step.get("action") == "create_project"
            for step in plan
        )

        if contains_project_creation:

            if not self.build_approval.can_build():

                return [
                    {
                        "status": "waiting_for_approval",
                        "reason": (
                            "Project build requires "
                            "user approval."
                        ),
                        "build_status": (
                            self.build_approval.get_status()
                        )
                    }
                ]

        # -----------------------------------------------------
        # Execute
        # -----------------------------------------------------

        results = []

        for step in plan:

            action = step["action"]

            # =================================================
            # OPEN APPLICATION
            # =================================================

            if action == "open_application":

                result = self.executor.open_application(
                    step["application"]
                )

            # =================================================
            # WAIT
            # =================================================

            elif action == "wait":

                self.computer.wait(
                    step.get("seconds", 2)
                )

                result = {
                    "status": "success",
                    "action": "wait"
                }

            # =================================================
            # TYPE TEXT
            # =================================================

            elif action == "type_text":

                if not self.security_manager.is_enabled("computer_control"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for Computer Control"
                    }

                if not self.permission_manager.is_allowed("Type Text"):
                    return {
                        "allowed": False,
                        "reason": "Permission denied for Type Text"
                    }

                self.computer.type_text(
                    step["text"]
                )

                result = {
                    "status": "success",
                    "action": "type_text"
                }

            # =================================================
            # PRESS KEY
            # =================================================

            elif action == "press_key":

                if not self.security_manager.is_enabled("computer_control"):
                    return {
                        "allowed": False,
                        "reason": "Security permission denied for Computer Control"
                    }

                if not self.permission_manager.is_allowed("Press Key"):
                    return {
                        "allowed": False,
                        "reason": "Permission denied for Press Key"
                    }

                self.computer.press_key(
                    step["key"]
                )

                result = {
                    "status": "success",
                    "action": "press_key",
                    "key": step["key"]
                }

            # =================================================
            # CREATE PROJECT
            # =================================================

            elif action == "create_project":

                result = self.project_builder.create_project(
                    step["name"],
                    step["type"]
                )

            # =================================================
            # CREATE FOLDER
            # =================================================

            elif action == "create_folder":

                result = self.files.create_folder(
                    step["path"]
                )

            # =================================================
            # CREATE FILE
            # =================================================

            elif action == "create_file":

                result = self.files.create_file(
                    step["path"]
                )

            # =================================================
            # WRITE FILE
            # =================================================

            elif action == "write_file":

                result = self.files.write_file(
                    step["path"],
                    step["content"]
                )

            # =================================================
            # READ FILE
            # =================================================

            elif action == "read_file":

                result = self.files.read_file(
                    step["path"]
                )

            # =================================================
            # RUN PYTHON
            # =================================================

            elif action == "run_python":

                task_result = (
                    self.task_runner.run_python_task(
                        step["path"]
                    )
                )

                if task_result["status"] == "success":

                    result = {
                        "status": "success",
                        "action": "run_python",
                        "path": task_result["path"],
                        "output": task_result["output"],
                        "return_code": (
                            task_result["return_code"]
                        )
                    }

                else:

                    result = {
                        "status": "error",
                        "action": "run_python",
                        "path": task_result.get(
                            "path"
                        ),
                        "output": task_result.get(
                            "output",
                            ""
                        ),
                        "message": task_result.get(
                            "error",
                            "Python execution failed."
                        ),
                        "return_code": task_result.get(
                            "return_code",
                            -1
                        )
                    }

            # =================================================
            # UNKNOWN ACTION
            # =================================================

            else:

                result = {
                    "status": "error",
                    "message": (
                        f"Unknown action: {action}"
                    )
                }

            # =================================================
            # VERIFICATION
            # =================================================

            verification = self.verifier.verify(
                result
            )

            result["verified"] = (
                verification["verified"]
            )

            result["verification_reason"] = (
                verification["reason"]
            )

            results.append(
                result
            )

            if not verification["verified"]:

                return results

        return results


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    print("PERSONAL AI AGENT: READY")