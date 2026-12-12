"""Screen Capture (MSS/PIL), Vision (OpenCV/NumPy), OCR (PaddleOCR/Tesseract), Desktop (PywinAuto/PyAutoGUI), and Browser (Playwright) Integration."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from PIL import Image, ImageGrab


def _pkg_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _require_permission(permissions: Any, resource: str) -> None:
    if permissions is None:
        return
    if not permissions.is_allowed(resource):
        raise PermissionError(
            f"Permission '{resource}' is required before executing this action."
        )


@dataclass(frozen=True)
class CapturedFrame:
    """In-memory captured screen image frame."""

    width: int
    height: int
    backend: str
    captured_at: str
    array: np.ndarray


@dataclass(frozen=True)
class ScreenObservation:
    """Structured Screen Understanding output combining capture, vision regions, OCR, and active window."""

    width: int
    height: int
    capture_backend: str
    vision_backend: str
    ocr_backend: str
    active_window: str
    mean_brightness: float
    edge_density: float
    detected_regions: list[dict[str, int]] = field(default_factory=list)
    extracted_text: str = ""
    observed_at: str = ""


class ScreenCaptureEngine:
    """Captures desktop screen regions using MSS when installed, or PIL.ImageGrab fallback."""

    @staticmethod
    def available_backend() -> str:
        return "mss" if _pkg_available("mss") else "pil_imagegrab"

    def capture(self, monitor_index: int = 1) -> CapturedFrame:
        now_utc = datetime.now(timezone.utc).isoformat()
        if _pkg_available("mss"):
            import mss  # type: ignore[import-not-found]

            with mss.mss() as sct:
                monitors = sct.monitors
                idx = monitor_index if 0 <= monitor_index < len(monitors) else 0
                raw = sct.grab(monitors[idx])
                arr = np.asarray(raw, dtype=np.uint8)[:, :, :3][:, :, ::-1]  # BGRA -> RGB
                h, w = arr.shape[:2]
                return CapturedFrame(
                    width=int(w),
                    height=int(h),
                    backend="mss",
                    captured_at=now_utc,
                    array=arr,
                )

        img = ImageGrab.grab()
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]
        return CapturedFrame(
            width=int(w),
            height=int(h),
            backend="pil_imagegrab",
            captured_at=now_utc,
            array=arr,
        )


class VisionAnalyzer:
    """Analyzes screenshots via OpenCV (cv2) or pure NumPy fallback, plus PaddleOCR / Tesseract OCR."""

    @staticmethod
    def available_vision_backend() -> str:
        return "opencv_cv2" if _pkg_available("cv2") else "numpy_gradient_fallback"

    @staticmethod
    def available_ocr_backend() -> str:
        if _pkg_available("paddleocr"):
            return "paddleocr"
        if _pkg_available("pytesseract"):
            return "tesseract"
        return "unavailable"

    def analyze_image(self, image_rgb: np.ndarray, *, max_regions: int = 8) -> dict[str, Any]:
        if image_rgb.ndim != 3:
            raise ValueError("Expected HxWx3 RGB numpy array.")
        gray = image_rgb.mean(axis=2).astype(np.float32)
        mean_brightness = round(float(gray.mean()), 2)

        if _pkg_available("cv2"):
            import cv2  # type: ignore[import-not-found]

            edges = cv2.Canny(image_rgb, 60, 160)
            edge_density = round(float((edges > 0).mean()), 4)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes: list[dict[str, int]] = []
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
                x, y, w, h = cv2.boundingRect(cnt)
                if w >= 24 and h >= 14:
                    boxes.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h)})
                if len(boxes) >= max_regions:
                    break
            return {
                "vision_backend": "opencv_cv2",
                "mean_brightness": mean_brightness,
                "edge_density": edge_density,
                "regions": boxes,
            }

        # Pure NumPy gradient fallback
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        mag = gx + gy
        edge_mask = mag > 35.0
        edge_density = round(float(edge_mask.mean()), 4)

        h_img, w_img = gray.shape
        tile_h = max(16, h_img // 4)
        tile_w = max(16, w_img // 4)
        regions: list[dict[str, int]] = []
        for ry in range(0, h_img, tile_h):
            for rx in range(0, w_img, tile_w):
                sub = edge_mask[ry : ry + tile_h, rx : rx + tile_w]
                if sub.size and float(sub.mean()) >= 0.015:
                    regions.append(
                        {
                            "x": int(rx),
                            "y": int(ry),
                            "width": int(sub.shape[1]),
                            "height": int(sub.shape[0]),
                        }
                    )
                    if len(regions) >= max_regions:
                        break
            if len(regions) >= max_regions:
                break

        return {
            "vision_backend": "numpy_gradient_fallback",
            "mean_brightness": mean_brightness,
            "edge_density": edge_density,
            "regions": regions,
        }

    def extract_text(self, image_rgb: np.ndarray) -> dict[str, Any]:
        if _pkg_available("paddleocr"):
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            res = ocr.ocr(image_rgb, cls=True) or []
            lines: list[str] = []
            for page in res:
                if not page:
                    continue
                for line in page:
                    if line and len(line) >= 2 and isinstance(line[1], (list, tuple)):
                        lines.append(str(line[1][0]))
            return {"ocr_backend": "paddleocr", "text": "\n".join(lines).strip()}

        if _pkg_available("pytesseract"):
            import pytesseract  # type: ignore[import-not-found]

            pil_img = Image.fromarray(image_rgb)
            text = str(pytesseract.image_to_string(pil_img) or "").strip()
            return {"ocr_backend": "tesseract", "text": text}

        return {
            "ocr_backend": "unavailable",
            "text": "",
            "note": "Install paddleocr or pytesseract (with Tesseract binary) for OCR text extraction.",
        }


class DesktopController:
    """Permission-gated Desktop inspection & control via PywinAuto / Win32 + PyAutoGUI."""

    def __init__(self, permissions: Any = None) -> None:
        self.permissions = permissions

    @staticmethod
    def capabilities() -> dict[str, bool]:
        return {
            "pyautogui_installed": _pkg_available("pyautogui"),
            "pywinauto_installed": _pkg_available("pywinauto"),
            "win32_user32_available": os.name == "nt",
        }

    @staticmethod
    def list_windows(limit: int = 20) -> list[dict[str, Any]]:
        if _pkg_available("pywinauto"):
            try:
                from pywinauto import Desktop  # type: ignore[import-not-found]

                wins = []
                for w in Desktop(backend="uia").windows():
                    title = str(w.window_text() or "").strip()
                    if title:
                        wins.append({"title": title, "backend": "pywinauto"})
                    if len(wins) >= limit:
                        return wins
                return wins
            except Exception:
                pass

        if os.name == "nt":
            titles: list[dict[str, Any]] = []
            user32 = ctypes.windll.user32

            @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            def _enum_proc(hwnd: int, _lparam: int) -> bool:
                if user32.IsWindowVisible(hwnd):
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(hwnd, buf, length + 1)
                        text = buf.value.strip()
                        if text:
                            titles.append({"title": text, "hwnd": int(hwnd), "backend": "win32_user32"})
                return len(titles) < limit

            user32.EnumWindows(_enum_proc, 0)
            return titles

        return []

    @staticmethod
    def active_window_title() -> str:
        if os.name == "nt":
            try:
                user32 = ctypes.windll.user32
                hwnd = user32.GetForegroundWindow()
                if hwnd:
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(hwnd, buf, length + 1)
                        return buf.value.strip()
            except Exception:
                return ""
        wins = DesktopController.list_windows(limit=1)
        return wins[0]["title"] if wins else ""

    def click(self, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        _require_permission(self.permissions, "Computer Control")
        import pyautogui

        if x is not None and y is not None:
            pyautogui.click(int(x), int(y))
        else:
            pyautogui.click()
        return {"status": "success", "action": "click", "x": x, "y": y}

    def type_text(self, text: str, interval: float = 0.02) -> dict[str, Any]:
        _require_permission(self.permissions, "Type Text")
        import pyautogui

        pyautogui.write(str(text), interval=float(interval))
        return {"status": "success", "action": "type_text", "length": len(str(text))}

    def press_key(self, key: str) -> dict[str, Any]:
        _require_permission(self.permissions, "Computer Control")
        import pyautogui

        pyautogui.press(str(key))
        return {"status": "success", "action": "press_key", "key": key}


class BrowserController:
    """Permission-gated Playwright headless browser controller with safe PageFetcher fallback."""

    def __init__(self, permissions: Any = None) -> None:
        self.permissions = permissions

    @staticmethod
    def capabilities() -> dict[str, bool]:
        return {
            "playwright_installed": _pkg_available("playwright"),
            "http_page_fetcher_available": True,
        }

    def inspect_url(self, url: str) -> dict[str, Any]:
        _require_permission(self.permissions, "Web Research")
        clean_url = str(url or "").strip()
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("Only http/https URLs are supported.")

        if _pkg_available("playwright"):
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                try:
                    page = browser.new_page()
                    page.goto(clean_url, wait_until="domcontentloaded", timeout=15000)
                    title = str(page.title() or "").strip()
                    text = str(page.inner_text("body") or "").strip()[:3000]
                    return {
                        "backend": "playwright_chromium",
                        "url": page.url,
                        "title": title,
                        "text_excerpt": text,
                    }
                finally:
                    browser.close()

        from web_research.page_fetcher import PageFetcher

        fetched = PageFetcher().fetch(clean_url)
        return {
            "backend": "http_page_fetcher_fallback",
            "url": fetched.final_url,
            "title": fetched.title,
            "text_excerpt": fetched.text[:3000],
        }


class ScreenObserver:
    """High-level Screen Observation & Screen Understanding pipeline."""

    def __init__(
        self,
        *,
        permissions: Any = None,
        capture_engine: ScreenCaptureEngine | None = None,
        vision_analyzer: VisionAnalyzer | None = None,
        desktop_controller: DesktopController | None = None,
    ) -> None:
        self.permissions = permissions
        self.capture_engine = capture_engine or ScreenCaptureEngine()
        self.vision_analyzer = vision_analyzer or VisionAnalyzer()
        self.desktop_controller = desktop_controller or DesktopController(permissions=permissions)

    def observe(self, *, run_ocr: bool = True, monitor_index: int = 1) -> ScreenObservation:
        _require_permission(self.permissions, "Computer Control")
        frame = self.capture_engine.capture(monitor_index=monitor_index)
        vision = self.vision_analyzer.analyze_image(frame.array)
        ocr_res = (
            self.vision_analyzer.extract_text(frame.array)
            if run_ocr
            else {"ocr_backend": self.vision_analyzer.available_ocr_backend(), "text": ""}
        )
        return ScreenObservation(
            width=frame.width,
            height=frame.height,
            capture_backend=frame.backend,
            vision_backend=str(vision["vision_backend"]),
            ocr_backend=str(ocr_res["ocr_backend"]),
            active_window=self.desktop_controller.active_window_title(),
            mean_brightness=float(vision["mean_brightness"]),
            edge_density=float(vision["edge_density"]),
            detected_regions=list(vision["regions"]),
            extracted_text=str(ocr_res.get("text") or ""),
            observed_at=frame.captured_at,
        )

    def capability_report(self) -> dict[str, Any]:
        return {
            "screen_capture": {
                "active_backend": self.capture_engine.available_backend(),
                "mss_installed": _pkg_available("mss"),
                "pil_imagegrab_available": True,
            },
            "vision": {
                "active_backend": self.vision_analyzer.available_vision_backend(),
                "opencv_installed": _pkg_available("cv2"),
                "numpy_available": True,
            },
            "ocr": {
                "active_backend": self.vision_analyzer.available_ocr_backend(),
                "paddleocr_installed": _pkg_available("paddleocr"),
                "pytesseract_installed": _pkg_available("pytesseract"),
            },
            "desktop_control": self.desktop_controller.capabilities(),
            "browser_control": BrowserController.capabilities(),
        }
