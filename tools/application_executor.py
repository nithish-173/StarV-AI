import os
import re
import shutil
import subprocess
from pathlib import Path


class ApplicationExecutor:
    """
    Discover and launch installed Windows desktop applications.

    Resolution order:
    1. Explicit executable or shortcut path
    2. Start Menu shortcuts
    3. Windows App Paths registry
    4. Executables available through PATH

    Does not use shell=True or construct shell commands.
    """

    ALIASES = {
        "vs code": ("visual studio code", "vs code", "vscode"),
        "vscode": ("visual studio code", "vscode", "vs code"),
        "visual studio code": ("visual studio code", "vscode", "vs code"),
        "google chrome": ("google chrome", "chrome"),
        "chrome": ("chrome", "google chrome"),
        "microsoft edge": ("microsoft edge", "edge"),
        "edge": ("microsoft edge", "edge"),
        "microsoft word": ("word", "microsoft word"),
        "word": ("word", "microsoft word"),
        "microsoft excel": ("excel", "microsoft excel"),
        "excel": ("excel", "microsoft excel"),
        "microsoft powerpoint": ("powerpoint", "microsoft powerpoint"),
        "powerpoint": ("powerpoint", "microsoft powerpoint"),
        "file explorer": ("file explorer", "explorer"),
        "windows explorer": ("file explorer", "explorer"),
        "explorer": ("explorer", "file explorer"),
        "calc": ("calculator", "calc"),
        "calculator": ("calculator", "calc"),
    }

    def __init__(self):
        self.applications = {
            "notepad": ("notepad.exe",),
            "calculator": ("calc.exe",),
            "calc": ("calc.exe",),
            "explorer": ("explorer.exe",),
            "file explorer": ("explorer.exe",),
        }

    @staticmethod
    def _normalize(value):
        value = str(value).strip().strip('"').strip("'")
        value = re.sub(r"\.(lnk|exe|com)$", "", value, flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]+", "", value.lower())

    def _candidate_names(self, application):
        original = application.strip().strip('"').strip("'")
        normalized = self._normalize(original)

        aliases = ()
        for alias_key, alias_values in self.ALIASES.items():
            if self._normalize(alias_key) == normalized:
                aliases = alias_values
                break

        candidates = [original, *aliases]

        for app_key, app_values in self.applications.items():
            if self._normalize(app_key) == normalized:
                candidates.extend(app_values)


        # Preserve order while removing duplicates.
        result = []
        seen = set()
        for candidate in candidates:
            key = self._normalize(candidate)
            if key and key not in seen:
                seen.add(key)
                result.append(candidate)

        return result

    @staticmethod
    def _start_menu_directories():
        locations = []

        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("ProgramData")

        if appdata:
            locations.append(
                Path(appdata) / "Microsoft/Windows/Start Menu/Programs"
            )

        if programdata:
            locations.append(
                Path(programdata) / "Microsoft/Windows/Start Menu/Programs"
            )

        return [location for location in locations if location.is_dir()]

    def _find_start_menu_shortcut(self, candidates):
        wanted = {self._normalize(name) for name in candidates}

        for directory in self._start_menu_directories():
            try:
                for shortcut in directory.rglob("*.lnk"):
                    if self._normalize(shortcut.stem) in wanted:
                        return shortcut
            except (OSError, PermissionError):
                continue

        return None

    @staticmethod
    def _find_registry_application(candidates):
        if os.name != "nt":
            return None

        try:
            import winreg
        except ImportError:
            return None

        roots = (
            winreg.HKEY_CURRENT_USER,
            winreg.HKEY_LOCAL_MACHINE,
        )

        views = (
            getattr(winreg, "KEY_WOW64_64KEY", 0),
            getattr(winreg, "KEY_WOW64_32KEY", 0),
        )

        base = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        wanted = {ApplicationExecutor._normalize(name) for name in candidates}

        for root in roots:
            for view in views:
                try:
                    with winreg.OpenKey(
                        root, base, 0, winreg.KEY_READ | view
                    ) as parent:
                        index = 0
                        while True:
                            try:
                                key_name = winreg.EnumKey(parent, index)
                                index += 1
                            except OSError:
                                break

                            if ApplicationExecutor._normalize(key_name) not in wanted:
                                continue

                            try:
                                with winreg.OpenKey(
                                    parent, key_name, 0, winreg.KEY_READ
                                ) as app_key:
                                    executable, _ = winreg.QueryValueEx(
                                        app_key, None
                                    )

                                executable = os.path.expandvars(executable)
                                candidate_path = Path(executable.strip('"'))

                                if candidate_path.is_file():
                                    return candidate_path
                            except (OSError, ValueError, TypeError):
                                continue

                except OSError:
                    continue

        return None

    @staticmethod
    def _find_path_executable(candidates):
        for name in candidates:
            possible_names = [name]

            if not Path(name).suffix:
                possible_names.append(name + ".exe")

            for possible_name in possible_names:
                found = shutil.which(possible_name)
                if not found:
                    continue

                executable = Path(found)

                # Do not execute batch files or shell scripts.
                if executable.suffix.lower() in {".exe", ".com"}:
                    return executable

        return None

    def resolve_application(self, application):
        """
        Return a discovered executable or Start Menu shortcut.
        Does not launch anything.
        """
        if os.name != "nt":
            return None

        if not isinstance(application, str) or not application.strip():
            return None

        requested = application.strip().strip('"').strip("'")
        candidates = self._candidate_names(requested)

        # Explicit paths are accepted only when the target exists.
        direct_path = Path(os.path.expandvars(os.path.expanduser(requested)))

        if direct_path.is_file():
            if direct_path.suffix.lower() in {".exe", ".com", ".lnk"}:
                return direct_path

        # Resolve core Windows applications independently of PATH.
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        system_apps = {
            "explorer": Path(system_root) / "explorer.exe",
            "file explorer": Path(system_root) / "explorer.exe",
            "calculator": Path(system_root) / "System32" / "calc.exe",
            "calc": Path(system_root) / "System32" / "calc.exe",
        }

        for candidate in candidates:
            system_app = system_apps.get(candidate.lower())
            if system_app and system_app.is_file():
                return system_app

        shortcut = self._find_start_menu_shortcut(candidates)
        if shortcut:
            return shortcut

        registry_path = self._find_registry_application(candidates)
        if registry_path:
            return registry_path

        executable = self._find_path_executable(candidates)
        if executable:
            return executable

        return None

    PACKAGED_APPS = {
        "notepad": "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App",
        "calculator": "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
        "calc": "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
    }

    def _find_packaged_app_id(self, application):
        candidates = [application, *self._candidate_names(application)]

        for candidate in candidates:
            normalized = self._normalize(candidate)

            for app_name, app_id in self.PACKAGED_APPS.items():
                if self._normalize(app_name) == normalized:
                    return app_id

        return None

    def open_application(self, application):
        if not isinstance(application, str) or not application.strip():
            return {
                "status": "error",
                "application": str(application),
                "message": "Application name cannot be empty.",
            }

        if os.name != "nt":
            return {
                "status": "error",
                "application": application,
                "message": "This application launcher currently supports Windows.",
            }

        # Launch Microsoft Store applications through Windows AppsFolder.
        packaged_app_id = self._find_packaged_app_id(application)

        if packaged_app_id:
            explorer = Path(
                os.environ.get("SystemRoot", r"C:\Windows")
            ) / "explorer.exe"

            try:
                subprocess.Popen(
                    [
                        str(explorer),
                        f"shell:AppsFolder\\{packaged_app_id}",
                    ],
                    shell=False,
                    close_fds=True,
                )

                return {
                    "status": "success",
                    "application": application,
                    "resolved_path": packaged_app_id,
                    "launch_method": "Windows AppsFolder (packaged app)",
                    "message": f"Application launch requested: {application}",
                }

            except (OSError, ValueError) as error:
                return {
                    "status": "error",
                    "application": application,
                    "resolved_path": packaged_app_id,
                    "message": f"Could not launch packaged application: {error}",
                }

        resolved = self.resolve_application(application)

        if resolved is None:
            return {
                "status": "error",
                "application": application,
                "message": (
                    f"Could not locate '{application}'. "
                    "Check that it is installed and has a Start Menu shortcut, "
                    "App Paths registry entry, PATH entry, or valid executable path."
                ),
            }

        try:
            if resolved.suffix.lower() == ".lnk":
                os.startfile(str(resolved))
                launch_method = "Start Menu shortcut"
            else:
                subprocess.Popen(
                    [str(resolved)],
                    cwd=str(resolved.parent),
                    shell=False,
                    close_fds=True,
                )
                launch_method = "Executable"

            return {
                "status": "success",
                "application": application,
                "resolved_path": str(resolved),
                "launch_method": launch_method,
                "message": f"Application launch requested: {application}",
            }

        except (OSError, ValueError) as error:
            return {
                "status": "error",
                "application": application,
                "resolved_path": str(resolved),
                "message": f"Could not launch application: {error}",
            }


if __name__ == "__main__":
    executor = ApplicationExecutor()

    tests = [
        "Notepad",
        "Calculator",
        "Google Chrome",
        "Visual Studio Code",
        "Antigravity",
        "Arduino IDE",
        "Microsoft Edge",
        "Word",
        "Excel",
        "PowerPoint",
        "File Explorer",
    ]

    print("APPLICATION DISCOVERY TEST (NO APPLICATIONS WILL BE OPENED)")
    for name in tests:
        result = executor.resolve_application(name)
        print(f"{name}: {result if result else 'NOT FOUND'}")
