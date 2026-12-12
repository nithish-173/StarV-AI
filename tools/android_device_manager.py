import ipaddress
import json
import os
import subprocess
import threading
import uuid

from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ADB_PATH = (
    Path.home()
    / "Downloads"
    / "platform-tools-latest-windows"
    / "platform-tools"
    / "adb.exe"
)

REGISTRY_PATH = PROJECT_ROOT / "data" / "android_devices.json"

MAX_DEVICES = 5
COMMAND_TIMEOUT = 15
PAIR_TIMEOUT = 30

# Strict Android application allowlist.
ANDROID_APP_PACKAGES = {
    "whatsapp": ("com.whatsapp",),
    "instagram": ("com.instagram.android",),
    "calendar": (
        "com.google.android.calendar",
        "com.android.calendar",
        "com.bbk.calendar",
        "com.vivo.calendar",
    ),
}

ANDROID_APP_ACTIONS = {
    "whatsapp": {"open", "close"},
    "instagram": {"open"},
    "calendar": {"open"},
}


class AndroidDeviceError(Exception):
    """Raised when an Android device operation cannot be completed."""


class AndroidDeviceManager:

    def __init__(self, adb_path=None, registry_path=None):
        configured_path = (
            adb_path
            or os.environ.get("PERSONAL_AI_ADB_PATH")
            or DEFAULT_ADB_PATH
        )

        self.adb_path = Path(configured_path).expanduser()
        self.registry_path = Path(registry_path or REGISTRY_PATH)
        self._lock = threading.RLock()

        if not self.adb_path.is_file():
            raise AndroidDeviceError(
                f"ADB executable not found: {self.adb_path}"
            )

        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.registry_path.exists():
            self._save_registry({"devices": []})

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_user_id(user_id):
        if (
            isinstance(user_id, bool)
            or not isinstance(user_id, int)
            or user_id <= 0
        ):
            raise AndroidDeviceError("Invalid authenticated user.")

        return user_id

    @staticmethod
    def _validate_host(host):
        try:
            address = ipaddress.ip_address(str(host).strip())
        except ValueError as exc:
            raise AndroidDeviceError(
                "Enter a valid device IP address."
            ) from exc

        if address.version != 4:
            raise AndroidDeviceError(
                "Only IPv4 addresses are supported currently."
            )

        return str(address)

    @staticmethod
    def _validate_port(port, field_name):
        if isinstance(port, bool):
            raise AndroidDeviceError(f"Invalid {field_name}.")

        try:
            value = int(port)
        except (TypeError, ValueError) as exc:
            raise AndroidDeviceError(
                f"Invalid {field_name}."
            ) from exc

        if not 1 <= value <= 65535:
            raise AndroidDeviceError(
                f"{field_name} must be between 1 and 65535."
            )

        return value

    @staticmethod
    def _validate_label(label):
        if not isinstance(label, str):
            raise AndroidDeviceError("Device name is required.")

        label = label.strip()

        if not label or len(label) > 60:
            raise AndroidDeviceError(
                "Device name must contain 1Ã¢â‚¬â€œ60 characters."
            )

        return label

    def _run_adb(self, arguments, timeout=COMMAND_TIMEOUT):
        command = [str(self.adb_path), *arguments]

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                check=False,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                ),
            )
        except subprocess.TimeoutExpired as exc:
            raise AndroidDeviceError("ADB command timed out.") from exc
        except OSError as exc:
            raise AndroidDeviceError("Could not execute ADB.") from exc

        return {
            "returncode": completed.returncode,
            "stdout": (completed.stdout or "").strip(),
            "stderr": (completed.stderr or "").strip(),
        }

    def _load_registry(self):
        try:
            with self.registry_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise AndroidDeviceError(
                "Android device registry could not be read."
            ) from exc

        if (
            not isinstance(data, dict)
            or not isinstance(data.get("devices"), list)
        ):
            raise AndroidDeviceError(
                "Android device registry has an invalid format."
            )

        return data

    def _save_registry(self, data):
        temporary_path = self.registry_path.with_suffix(".tmp")

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=2)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, self.registry_path)

        except OSError as exc:
            raise AndroidDeviceError(
                "Could not safely save Android device registry."
            ) from exc

        finally:
            if temporary_path.exists():
                temporary_path.unlink(missing_ok=True)

    def _get_adb_devices(self):
        result = self._run_adb(["devices", "-l"])

        if result["returncode"] != 0:
            raise AndroidDeviceError(
                "Could not retrieve ADB device status."
            )

        devices = {}

        for line in result["stdout"].splitlines()[1:]:
            parts = line.split()

            if len(parts) < 2:
                continue

            serial, state = parts[0], parts[1]
            metadata = {}

            for item in parts[2:]:
                if ":" in item:
                    key, value = item.split(":", 1)
                    metadata[key] = value

            devices[serial] = {
                "serial": serial,
                "state": state,
                "model": metadata.get("model", "Android device"),
                "product": metadata.get("product", ""),
                "device": metadata.get("device", ""),
            }

        return devices

    def detect_connected_devices(self, user_id):
        """Detect ready ADB devices that are not registered to any user."""
        user_id = self._validate_user_id(user_id)

        with self._lock:
            registry = self._load_registry()
            registered_serials = {
                item["serial"]
                for item in registry["devices"]
            }

            connected = self._get_adb_devices()

            return [
                {
                    "serial": device["serial"],
                    "model": device["model"],
                    "product": device["product"],
                    "device": device["device"],
                    "status": device["state"],
                }
                for device in connected.values()
                if (
                    device["state"] == "device"
                    and device["serial"] not in registered_serials
                )
            ]

    def register_existing_device(self, user_id, serial, slot, label):
        """Register an already-connected ADB device without pairing or reconnecting."""
        user_id = self._validate_user_id(user_id)
        label = self._validate_label(label)

        if isinstance(slot, bool) or not isinstance(slot, int):
            raise AndroidDeviceError("Invalid device slot.")

        if not 1 <= slot <= MAX_DEVICES:
            raise AndroidDeviceError("Device slot must be between 1 and 5.")

        if not isinstance(serial, str) or not serial.strip():
            raise AndroidDeviceError("Invalid Android device serial.")

        serial = serial.strip()

        with self._lock:
            registry = self._load_registry()
            devices = registry["devices"]

            # Verify the exact serial is currently connected and ready.
            actual = self._get_adb_devices().get(serial)

            if not actual or actual["state"] != "device":
                raise AndroidDeviceError(
                    "Selected Android device is no longer connected or authorized."
                )

            existing = next(
                (item for item in devices if item["serial"] == serial),
                None,
            )

            if existing:
                if existing["user_id"] != user_id:
                    raise AndroidDeviceError(
                        "This device is registered to another user."
                    )
                raise AndroidDeviceError(
                    "This Android device is already registered."
                )

            user_devices = [
                item for item in devices
                if item["user_id"] == user_id
            ]

            if len(user_devices) >= MAX_DEVICES:
                raise AndroidDeviceError(
                    "Maximum of five Android devices reached."
                )

            if any(item["slot"] == slot for item in user_devices):
                raise AndroidDeviceError(
                    f"Device slot {slot} is already occupied."
                )

            if any(
                item["label"].lower() == label.lower()
                for item in user_devices
            ):
                raise AndroidDeviceError(
                    "A device with this name is already registered."
                )

            now = self._now()

            record = {
                "device_id": str(uuid.uuid4()),
                "slot": slot,
                "user_id": user_id,
                "label": label,
                "serial": serial,
                "model": actual["model"],
                "approved": True,
                "manual_disconnect": False,
                "created_at": now,
                "last_seen": now,
            }

            devices.append(record)
            self._save_registry(registry)

            return {
                "device_id": record["device_id"],
                "slot": record["slot"],
                "label": record["label"],
                "serial": record["serial"],
                "model": record["model"],
                "status": "connected",
                "message": "Existing Android device registered successfully.",
            }
    def list_devices(self, user_id):
        user_id = self._validate_user_id(user_id)

        with self._lock:
            registry = self._load_registry()

            # Filter by owner before querying ADB.
            owned_devices = [
                record
                for record in registry["devices"]
                if record["user_id"] == user_id
            ]

            if not owned_devices:
                return []

            connected = self._get_adb_devices()
            result = []

            for record in owned_devices:
                serial = record["serial"]
                actual = connected.get(serial)
                approved = record["approved"]

                if not approved:
                    status = "authorization_required"
                elif record["manual_disconnect"]:
                    status = "disconnected_by_user"
                elif actual and actual["state"] == "device":
                    status = "connected"
                elif actual:
                    status = actual["state"]
                else:
                    status = "disconnected"

                result.append({
                    "device_id": record["device_id"],
                    "slot": record["slot"],
                    "label": record["label"],
                    "serial": serial,
                    "model": (
                        actual["model"] if actual else record["model"]
                    ),
                    "status": status,
                    "approved": approved,
                    "manual_disconnect": record["manual_disconnect"],
                    "last_seen": record["last_seen"],
                })

            return result

    def get_device_info(self, user_id, device_id):
        user_id = self._validate_user_id(user_id)

        if not isinstance(device_id, str) or not device_id.strip():
            raise AndroidDeviceError("A valid device ID is required.")

        device_id = device_id.strip()

        with self._lock:
            registry = self._load_registry()

            record = next(
                (
                    item for item in registry["devices"]
                    if item["device_id"] == device_id
                    and item["user_id"] == user_id
                ),
                None,
            )

            if record is None:
                raise AndroidDeviceError("Registered device not found.")

            if not record["approved"]:
                raise AndroidDeviceError("Device authorization is required.")

            if record["manual_disconnect"]:
                raise AndroidDeviceError(
                    "Device was manually disconnected. Reconnection requires user approval."
                )

            serial = record["serial"]
            connected = self._get_adb_devices()
            actual = connected.get(serial)

            if not actual or actual.get("state") != "device":
                raise AndroidDeviceError("Device is not currently connected.")

            def read_property(property_name):
                result = self._run_adb([
                    "-s", serial, "shell", "getprop", property_name
                ])

                if result["returncode"] != 0:
                    raise AndroidDeviceError(
                        "Unable to read Android device information."
                    )

                return result["stdout"].strip()

            manufacturer = read_property("ro.product.manufacturer")
            model = read_property("ro.product.model")
            android_version = read_property("ro.build.version.release")
            android_sdk = read_property("ro.build.version.sdk")

            battery_result = self._run_adb([
                "-s", serial, "shell", "dumpsys", "battery"
            ])

            if battery_result["returncode"] != 0:
                raise AndroidDeviceError("Unable to read battery information.")

            battery_values = {}

            for line in battery_result["stdout"].splitlines():
                if ":" not in line:
                    continue

                key, value = line.split(":", 1)
                battery_values[key.strip().lower()] = value.strip()

            def parse_integer(key):
                try:
                    return int(battery_values[key])
                except (KeyError, TypeError, ValueError):
                    return None

            battery_level = parse_integer("level")
            battery_temperature = parse_integer("temperature")
            battery_status_code = parse_integer("status")
            plugged_code = parse_integer("plugged")

            charging_status = {
                2: "charging",
                3: "discharging",
                4: "not_charging",
                5: "full",
            }.get(battery_status_code, "unknown")

            plugged_status = {
                0: "unplugged",
                1: "ac",
                2: "usb",
                4: "wireless",
                8: "dock",
            }.get(plugged_code, "unknown")

            return {
                "device_id": record["device_id"],
                "slot": record["slot"],
                "label": record["label"],
                "manufacturer": manufacturer or None,
                "model": model or record["model"],
                "android_version": android_version or None,
                "android_sdk": android_sdk or None,
                "status": "connected",
                "battery": {
                    "level": battery_level,
                    "charging_status": charging_status,
                    "plugged": plugged_status,
                    "temperature_celsius": (
                        battery_temperature / 10
                        if battery_temperature is not None
                        else None
                    ),
                },
            }

    def pair_and_connect(
        self,
        user_id,
        label,
        host,
        pairing_port,
        connect_port,
        pairing_code,
    ):
        user_id = self._validate_user_id(user_id)
        label = self._validate_label(label)
        host = self._validate_host(host)

        pairing_port = self._validate_port(
            pairing_port, "Pairing port"
        )
        connect_port = self._validate_port(
            connect_port, "Connection port"
        )

        if (
            not isinstance(pairing_code, str)
            or not pairing_code.isdigit()
            or not 4 <= len(pairing_code) <= 12
        ):
            raise AndroidDeviceError(
                "The pairing code has an invalid format."
            )

        pairing_endpoint = f"{host}:{pairing_port}"
        serial = f"{host}:{connect_port}"

        with self._lock:
            registry = self._load_registry()
            devices = registry["devices"]

            existing = next(
                (
                    item for item in devices
                    if item["serial"] == serial
                ),
                None,
            )

            if existing and existing["user_id"] != user_id:
                raise AndroidDeviceError(
                    "This device endpoint is registered to another user."
                )

            if existing and existing["approved"]:
                raise AndroidDeviceError(
                    "This device is already authorized. "
                    "Disconnect it before requesting fresh pairing."
                )

            user_devices = [
                item for item in devices
                if item["user_id"] == user_id
            ]

            if existing is None and len(user_devices) >= MAX_DEVICES:
                raise AndroidDeviceError(
                    "Maximum of five devices reached for this user."
                )

            if any(
                item["device_id"] != (
                    existing["device_id"] if existing else None
                )
                and item["user_id"] == user_id
                and item["label"].lower() == label.lower()
                for item in devices
            ):
                raise AndroidDeviceError(
                    "This device name is already in use."
                )

            occupied_slots = {
                item["slot"] for item in user_devices
                if item is not existing
            }

            if existing:
                slot = existing["slot"]
            else:
                slot = next(
                    (
                        number for number in range(1, MAX_DEVICES + 1)
                        if number not in occupied_slots
                    ),
                    None,
                )

            if slot is None:
                raise AndroidDeviceError(
                    "No available device slot."
                )

            pair_result = self._run_adb(
                ["pair", pairing_endpoint, pairing_code],
                timeout=PAIR_TIMEOUT,
            )

            if pair_result["returncode"] != 0:
                raise AndroidDeviceError(
                    "Phone pairing failed. Check its pairing code and port."
                )

            # The pairing code is transient and is never persisted.
            connect_result = self._run_adb(["connect", serial])
            actual = self._get_adb_devices().get(serial)

            is_connected = bool(
                actual and actual["state"] == "device"
            )

            if existing:
                existing.update({
                    "label": label,
                    "approved": True,
                    "manual_disconnect": False,
                    "model": (
                        actual["model"] if actual else existing["model"]
                    ),
                    "last_seen": self._now() if is_connected else None,
                    "reauthorized_at": self._now(),
                    "disconnected_at": None,
                })
                record = existing
            else:
                record = {
                    "device_id": str(uuid.uuid4()),
                    "slot": slot,
                    "user_id": user_id,
                    "label": label,
                    "serial": serial,
                    "model": (
                        actual["model"] if actual else "Android device"
                    ),
                    "approved": True,
                    "manual_disconnect": False,
                    "created_at": self._now(),
                    "last_seen": self._now() if is_connected else None,
                }
                devices.append(record)

            self._save_registry(registry)

            return {
                "device_id": record["device_id"],
                "slot": record["slot"],
                "label": label,
                "serial": serial,
                "status": "connected" if is_connected else "disconnected",
                "message": (
                    "Phone paired and connection verified."
                    if is_connected
                    else "Pairing succeeded, but connection is not verified."
                ),
                "adb_message": (
                    connect_result["stdout"]
                    if is_connected else ""
                ),
            }
    def resolve_target_device(self, user_id, device_slot=None):
        """
        Resolve one approved, connected device belonging to the
        authenticated user. This method never changes the registry.
        """
        user_id = self._validate_user_id(user_id)

        if device_slot is not None:
            if (
                isinstance(device_slot, bool)
                or not isinstance(device_slot, int)
                or device_slot <= 0
            ):
                raise AndroidDeviceError("Invalid device slot.")

        with self._lock:
            registry = self._load_registry()
            actual_devices = self._get_adb_devices()

            if device_slot is not None:
                candidates = [
                    item for item in registry["devices"]
                    if isinstance(item, dict)
                    and item.get("user_id") == user_id
                    and item.get("slot") == device_slot
                ]

                if len(candidates) != 1:
                    raise AndroidDeviceError(
                        "The requested registered device slot was not found."
                    )

                record = candidates[0]

                if record.get("approved") is not True:
                    raise AndroidDeviceError(
                        "Device authorization is required."
                    )

                if record.get("manual_disconnect") is True:
                    raise AndroidDeviceError(
                        "Device was manually disconnected."
                    )

                serial = record.get("serial")
                actual = actual_devices.get(serial)

                if not serial or not actual or actual.get("state") != "device":
                    raise AndroidDeviceError(
                        "The requested device is not currently connected."
                    )

                selected = record

            else:
                eligible = []

                for item in registry["devices"]:
                    if not isinstance(item, dict):
                        continue

                    if item.get("user_id") != user_id:
                        continue

                    if item.get("approved") is not True:
                        continue

                    if item.get("manual_disconnect") is True:
                        continue

                    serial = item.get("serial")
                    actual = actual_devices.get(serial)

                    if serial and actual and actual.get("state") == "device":
                        eligible.append(item)

                if not eligible:
                    raise AndroidDeviceError(
                        "No approved connected Android device is available."
                    )

                if len(eligible) > 1:
                    raise AndroidDeviceError(
                        "Multiple approved devices are connected. "
                        "Please specify the device slot."
                    )

                selected = eligible[0]

            return {
                "device_id": selected["device_id"],
                "slot": selected["slot"],
                "label": selected["label"],
                "serial": selected["serial"],
                "model": selected.get("model", ""),
            }
    def _get_authorized_app_device(self, user_id, device_id):
        user_id = self._validate_user_id(user_id)

        if not isinstance(device_id, str) or not device_id.strip():
            raise AndroidDeviceError("A valid device ID is required.")

        with self._lock:
            registry = self._load_registry()

            record = next(
                (
                    item for item in registry["devices"]
                    if item["device_id"] == device_id.strip()
                    and item["user_id"] == user_id
                ),
                None,
            )

            if record is None:
                raise AndroidDeviceError("Registered device not found.")

            if not record["approved"]:
                raise AndroidDeviceError("Device authorization is required.")

            if record["manual_disconnect"]:
                raise AndroidDeviceError(
                    "Device was manually disconnected."
                )

            serial = record["serial"]
            actual = self._get_adb_devices().get(serial)

            if not actual or actual.get("state") != "device":
                raise AndroidDeviceError(
                    "Device is not currently connected."
                )

            return serial

    def open_application(self, user_id, device_id, application):
        if not isinstance(application, str):
            raise AndroidDeviceError("Invalid application.")

        app = application.strip().lower()

        if app not in ANDROID_APP_PACKAGES:
            raise AndroidDeviceError("Application is not allowlisted.")

        if "open" not in ANDROID_APP_ACTIONS[app]:
            raise AndroidDeviceError("Opening this application is not permitted.")

        serial = self._get_authorized_app_device(user_id, device_id)

        packages = ANDROID_APP_PACKAGES[app]
        installed_package = None

        for package in packages:
            result = self._run_adb([
                "-s", serial, "shell", "pm", "path", package
            ])

            if result["returncode"] == 0 and result["stdout"]:
                installed_package = package
                break

        if installed_package is None:
            raise AndroidDeviceError(
                "The approved application is not installed on this device."
            )

        result = self._run_adb([
            "-s", serial, "shell", "monkey",
            "-p", installed_package,
            "-c", "android.intent.category.LAUNCHER",
            "1",
        ])

        if result["returncode"] != 0:
            raise AndroidDeviceError("Android application launch failed.")

        return {
            "status": "success",
            "action": "open_application",
            "application": app,
            "package": installed_package,
            "device_id": device_id,
        }

    def close_application(self, user_id, device_id, application):
        if not isinstance(application, str):
            raise AndroidDeviceError("Invalid application.")

        app = application.strip().lower()

        if app not in ANDROID_APP_PACKAGES:
            raise AndroidDeviceError("Application is not allowlisted.")

        if "close" not in ANDROID_APP_ACTIONS[app]:
            raise AndroidDeviceError("Closing this application is not permitted.")

        serial = self._get_authorized_app_device(user_id, device_id)
        package = ANDROID_APP_PACKAGES[app][0]

        result = self._run_adb([
            "-s", serial, "shell", "am", "force-stop", package
        ])

        if result["returncode"] != 0:
            raise AndroidDeviceError("Android application close failed.")

        return {
            "status": "success",
            "action": "close_application",
            "application": app,
            "package": package,
            "device_id": device_id,
        }
    def reconnect(self, user_id, device_id):
        user_id = self._validate_user_id(user_id)

        with self._lock:
            registry = self._load_registry()

            record = next(
                (
                    item
                    for item in registry["devices"]
                    if item["device_id"] == device_id
                    and item["user_id"] == user_id
                ),
                None,
            )

            if record is None:
                raise AndroidDeviceError("Device not found.")

            if not record["approved"] or record["manual_disconnect"]:
                raise AndroidDeviceError(
                    "Fresh user approval is required before reconnecting."
                )

            result = self._run_adb(
                ["connect", record["serial"]]
            )

            actual = self._get_adb_devices().get(record["serial"])
            is_connected = bool(
                actual and actual["state"] == "device"
            )

            if is_connected:
                record["last_seen"] = self._now()

                if actual.get("model"):
                    record["model"] = actual["model"]

                self._save_registry(registry)

            return {
                "device_id": device_id,
                "status": "connected" if is_connected else "disconnected",
                "message": (
                    "Device connection verified."
                    if is_connected
                    else "Connection could not be verified."
                ),
                "adb_message": result["stdout"],
            }

    def remove_device(self, user_id, device_id):
        user_id = self._validate_user_id(user_id)

        with self._lock:
            registry = self._load_registry()

            record = next(
                (
                    item
                    for item in registry["devices"]
                    if item["device_id"] == device_id
                    and item["user_id"] == user_id
                ),
                None,
            )

            if record is None:
                raise AndroidDeviceError("Device not found.")

            result = self._run_adb(
                ["disconnect", record["serial"]]
            )

            adb_message = (
                result.get("stderr", "") or result.get("stdout", "")
            ).strip()

            already_disconnected = (
                result["returncode"] != 0
                and "no such device" in adb_message.lower()
            )

            if result["returncode"] != 0 and not already_disconnected:
                raise AndroidDeviceError(
                    adb_message
                    or "ADB could not disconnect the device. Registration was retained."
                )

            slot = record.get("slot")

            registry["devices"] = [
                item
                for item in registry["devices"]
                if not (
                    item["device_id"] == device_id
                    and item["user_id"] == user_id
                )
            ]

            self._save_registry(registry)

            return {
                "device_id": device_id,
                "slot": slot,
                "status": "removed",
                "message": (
                    "Device disconnected and registration removed. "
                    "Fresh pairing approval is required to register it again."
                ),
                "adb_message": adb_message or result.get("stdout", ""),
            }
    def disconnect(self, user_id, device_id):
        user_id = self._validate_user_id(user_id)

        with self._lock:
            registry = self._load_registry()

            record = next(
                (
                    item
                    for item in registry["devices"]
                    if item["device_id"] == device_id
                    and item["user_id"] == user_id
                ),
                None,
            )

            if record is None:
                raise AndroidDeviceError("Device not found.")

            # Revoke authorization before attempting ADB disconnect.
            record["approved"] = False
            record["manual_disconnect"] = True
            record["disconnected_at"] = self._now()

            self._save_registry(registry)

            result = self._run_adb(
                ["disconnect", record["serial"]]
            )

            return {
                "device_id": device_id,
                "status": "disconnected_by_user",
                "authorization_revoked": True,
                "message": (
                    "Device authorization revoked. "
                    "Fresh approval is required."
                ),
                "adb_message": result["stdout"],
            }




