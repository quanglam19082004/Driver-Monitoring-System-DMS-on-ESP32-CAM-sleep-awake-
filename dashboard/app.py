"""Streamlit Dashboard for ESP32-CAM Driver Monitoring System (Baseline vs. Pruned Int8)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

try:
    import cv2

    HAS_OPENCV = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

try:
    import mediapipe as mp

    HAS_MEDIAPIPE = True
except ImportError:
    mp = None  # type: ignore[assignment]
    HAS_MEDIAPIPE = False

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import serial
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import streamlit as st

from serial_client import ESP32DMSClient, ESP32ProtocolError

st.set_page_config(
    page_title="ESP32-CAM DMS — Convex Channel Pruning",
    page_icon="👁️",
    layout="wide",
)

# Keep KPI metric values readable without ellipsis truncation inside narrow columns.
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        line-height: 1.3 !important;
        overflow: visible !important;
        text-overflow: unset !important;
        white-space: normal !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_LABELS = {0: "AWAKE (Tỉnh táo)", 1: "SLEEPY (Buồn ngủ)"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
FACE_HOLD_MAX_FRAMES = 5
EYE_EMA_ALPHA = 0.5
RIGHT_EYE_LANDMARKS = (33, 133, 159, 145, 160, 144, 158, 153)
LEFT_EYE_LANDMARKS = (362, 263, 386, 374, 385, 380, 387, 373)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
ROTATE_OPTIONS = {
    "0": "0°",
    "90_cw": "90° thuận chiều",
    "90_ccw": "90° ngược chiều",
    "180": "180°",
}


class WebcamDeviceError(RuntimeError):
    """Raised when no local webcam, stream URL, or video file can be opened."""


class VideoEndedSignal(Exception):
    """Raised cleanly when a non-looping demo video reaches the end."""


def mediapipe_tracker_mode() -> str:
    """Return active MediaPipe tracker backend: 'solutions', 'tasks', or 'none'."""
    if not HAS_MEDIAPIPE or mp is None:
        return "none"
    solutions = getattr(mp, "solutions", None)
    if solutions is not None and hasattr(solutions, "face_mesh"):
        return "solutions"
    if hasattr(mp, "tasks"):
        return "tasks"
    return "none"


def opencv_face_track_ready() -> tuple[bool, str]:
    """Check that OpenCV and either MediaPipe or Haar cascade are available."""
    if not HAS_OPENCV or cv2 is None:
        return False, "Chưa cài `opencv-contrib-python` / `opencv-python`. Chạy: `pip install \"opencv-contrib-python>=4.10,<5\"`"
    if mediapipe_tracker_mode() != "none":
        return True, ""
    if not hasattr(cv2, "CascadeClassifier"):
        return (
            False,
            f"Phiên bản OpenCV hiện tại ({getattr(cv2, '__version__', '?')}) không có `CascadeClassifier` và chưa cài `mediapipe`.",
        )
    face_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not face_xml.exists():
        return False, f"Không tìm thấy `{face_xml}`."
    return True, ""


@st.cache_resource
def get_shared_client() -> ESP32DMSClient:
    """Keep one process-wide ESP32DMSClient instance across Streamlit F5 browser reloads."""
    return ESP32DMSClient()


@st.cache_resource
def get_shared_capture_holder() -> dict[str, Any]:
    """Track the latest active VideoCapture handle so F5 reloads can release stale streams."""
    return {"cap": None}


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "client": None,
        "sys_info": None,
        "selected_model_id": ESP32DMSClient.MODEL_PRUNED,
        "selected_baudrate": 460800,
        "live_running": False,
        "live_source_mode": "video_demo",
        "video_input_method": "upload",
        "video_local_path": "",
        "video_stride": 5,
        "video_loop": True,
        "video_frame_started": False,
        "ext_cam_source": "0",
        "eye_side": "right",
        "rotate_mode": "0",
        "mirror_frame": False,
        "eye_scale_factor": 1.65,
        "use_clahe": False,
        "face_status": "missing",
        "tracker_backend_used": "haar",
        "live_last_res": None,
        "live_last_img": None,
        "live_last_webcam_preview": None,
        "live_last_warn": "",
        "live_info_msg": "",
        "live_history": [],
        "sleepy_streak": 0,
        "dropped_frames": 0,
        "webcam_cap": None,
        "last_face_box": None,
        "face_miss_count": 0,
        "ema_eye_box": None,
        "bench_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if st.session_state["client"] is None:
        st.session_state["client"] = get_shared_client()


def reset_eye_tracking_state() -> None:
    st.session_state["last_face_box"] = None
    st.session_state["face_miss_count"] = 0
    st.session_state["ema_eye_box"] = None
    st.session_state["face_status"] = "missing"


def release_webcam() -> None:
    holder = get_shared_capture_holder()
    for cap in (st.session_state.get("webcam_cap"), holder.get("cap")):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    st.session_state["webcam_cap"] = None
    holder["cap"] = None
    st.session_state["video_frame_started"] = False
    reset_eye_tracking_state()
    st.session_state["live_last_webcam_preview"] = None


@st.cache_resource
def load_face_cascade() -> Any:
    if not HAS_OPENCV or cv2 is None or not hasattr(cv2, "CascadeClassifier"):
        return None
    face_xml = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(face_xml)
    return None if cascade.empty() else cascade


@st.cache_resource
def load_mediapipe_face_mesh() -> tuple[str, Any]:
    """Load MediaPipe FaceMesh (solutions API) or FaceLandmarker (tasks API) safely."""
    mode = mediapipe_tracker_mode()
    if mode == "solutions" and mp is not None:
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return "solutions", mesh

    if mode == "tasks" and mp is not None:
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            if not FACE_LANDMARKER_PATH.exists():
                FACE_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(FACE_LANDMARKER_PATH))

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            return "tasks", landmarker
        except Exception:
            return "none", None

    return "none", None


@st.cache_resource
def get_clahe() -> Any:
    if not HAS_OPENCV or cv2 is None:
        return None
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _probe_http_camera_state(url: str) -> tuple[str, str]:
    """Inspect an HTTP camera endpoint only after VideoCapture fails.

    Returns (state_code, detail) where state_code is one of:
    'busy', 'remote_page', 'inactive', 'html', 'http_error', 'unreachable'.
    """
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            snippet = resp.read(4096).decode("utf-8", errors="ignore")
            low = snippet.lower()
            if "text/html" in ctype or "<html" in low or "<!doctype html" in low:
                if "droidcam_busy" in low or "droidcam is busy" in low:
                    return "busy", ""
                if "droidcam remote" in low:
                    return "remote_page", ""
                if "video_inactive" in low or "video inactive" in low:
                    return "inactive", ""
                return "html", ctype or "text/html"
            return "stream", ctype
    except urllib.error.HTTPError as exc:
        return "http_error", f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return "unreachable", str(exc)


def _open_url_capture(url: str) -> Any | None:
    """Try opening an IP camera URL cleanly with FFmpeg and bounded open/read timeouts."""
    assert cv2 is not None
    backend = cv2.CAP_FFMPEG if hasattr(cv2, "CAP_FFMPEG") else cv2.CAP_ANY
    params: list[int] = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3500])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3500])

    try:
        cap = cv2.VideoCapture(url, backend, params) if params else cv2.VideoCapture(url, backend)
    except (cv2.error, TypeError):
        cap = cv2.VideoCapture(url, backend)

    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if cap.isOpened():
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
    cap.release()
    return None


def _raise_url_open_error(url: str, state: str | None = None, detail: str = "") -> None:
    if state is None:
        state, detail = _probe_http_camera_state(url)
    if state == "busy":
        raise WebcamDeviceError(
            f"DroidCam tại `{url}` đang báo bận (`DroidCam is Busy`). App DroidCam/OBS trên iPhone "
            "chỉ cho phép 1 kết nối video tại một thời điểm — hãy **đóng tab trình duyệt** (Chrome/Edge) "
            "hoặc tắt **DroidCam Client / OBS** đang mở link này rồi bấm `▶ Bật Live Inference` lại."
        )
    if state == "inactive":
        raise WebcamDeviceError(
            f"Camera trên `{url}` đang tạm dừng (`Video Inactive`). Hãy bật lại camera trong app DroidCam trên điện thoại."
        )
    if state == "remote_page":
        raise WebcamDeviceError(
            f"`{url}` là trang điều khiển DroidCam Remote (HTML), không phải luồng video. "
            f"Hãy dùng `{url.rstrip('/')}/video` và đảm bảo không có tab trình duyệt nào khác đang xem stream."
        )
    if state == "html":
        raise WebcamDeviceError(
            f"URL `{url}` trả về trang HTML ({detail}) thay vì luồng video MJPEG/RTSP."
        )
    if state == "http_error":
        raise WebcamDeviceError(
            f"Camera URL `{url}` trả về lỗi `{detail}`. Kiểm tra lại đường dẫn (`/video`, `/mjpegfeed`...)."
        )
    raise WebcamDeviceError(
        f"Không kết nối được tới Camera URL `{url}` ({detail or 'Timeout'}). "
        "Kiểm tra điện thoại và PC cùng Wi-Fi, app DroidCam đang mở trên màn hình và không bị tường lửa chặn."
    )


def open_video_source(source: str | int, is_video: bool = False) -> Any:
    """Open video file, MJPEG/RTSP URL, or numeric camera index (DSHOW/MSMF/ANY) cleanly."""
    if cv2 is None:
        raise WebcamDeviceError("Thư viện opencv-python chưa sẵn sàng.")

    src_str = str(source).strip()
    if is_video:
        if not src_str or not Path(src_str).is_file():
            raise WebcamDeviceError(f"Không tìm thấy file video: `{src_str or '(trống)'}`.")
        cap = cv2.VideoCapture(src_str)
        if not cap.isOpened():
            cap.release()
            raise WebcamDeviceError(f"Không mở được file video: `{src_str}`.")
        return cap

    if isinstance(source, int) or src_str.isdigit():
        idx = int(src_str)
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(idx, backend)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                for _ in range(4):
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None:
                        return cap
            cap.release()
        raise WebcamDeviceError(
            f"Không mở được Camera index `{idx}`. Hãy kiểm tra ứng dụng Iriun / DroidCam / OBS Virtual Camera đang bật, "
            "thử đổi index (`0`, `1`, `2`), hoặc dán URL MJPEG (ví dụ `http://192.168.1.11:4747/video`)."
        )

    if not src_str:
        raise WebcamDeviceError("Vui lòng nhập chỉ số Camera (0, 1...) hoặc URL luồng MJPEG.")

    if "://" not in src_str and ":" in src_str and not Path(src_str).exists():
        src_str = f"http://{src_str}"

    cap = _open_url_capture(src_str)
    if cap is not None:
        return cap

    if src_str.lower().startswith(("http://", "https://")):
        state, detail = _probe_http_camera_state(src_str)
        if state == "remote_page" and not src_str.rstrip("/").endswith("/video"):
            video_url = f"{src_str.rstrip('/')}/video"
            cap = _open_url_capture(video_url)
            if cap is not None:
                return cap
            _raise_url_open_error(video_url)
        _raise_url_open_error(src_str, state=state, detail=detail)

    raise WebcamDeviceError(
        f"Không kết nối được tới Camera URL `{src_str}`. Kiểm tra lại đường dẫn luồng RTSP/MJPEG."
    )


def _apply_frame_transform(frame_bgr: np.ndarray, rotate_mode: str, mirror: bool) -> np.ndarray:
    """Apply optional 90/180 rotation and horizontal mirror to BGR frame."""
    assert cv2 is not None
    if rotate_mode == "90_cw":
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_mode == "90_ccw":
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate_mode == "180":
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if mirror:
        frame_bgr = cv2.flip(frame_bgr, 1)
    return frame_bgr


def _clamp_square_crop(cx: float, cy: float, side: float, w_img: int, h_img: int) -> tuple[int, int, int, int]:
    """Clamp a centered square ROI within image bounds without distorting 1:1 aspect."""
    s = max(16, min(int(round(side)), w_img, h_img))
    x1 = max(0, min(w_img - s, int(round(cx - s * 0.5))))
    y1 = max(0, min(h_img - s, int(round(cy - s * 0.5))))
    return x1, y1, x1 + s, y1 + s


def _detect_eye_mediapipe(
    frame_bgr: np.ndarray,
    eye_side: str,
    scale_factor: float,
) -> dict[str, Any] | None:
    """Detect face and eye contour center/width using MediaPipe FaceMesh or FaceLandmarker."""
    assert cv2 is not None
    if mediapipe_tracker_mode() == "none":
        return None
    mp_mode, mp_model = load_mediapipe_face_mesh()
    if mp_mode == "none" or mp_model is None:
        return None

    h_img, w_img = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    landmarks = None

    if mp_mode == "solutions":
        res = mp_model.process(frame_rgb)
        if res.multi_face_landmarks:
            landmarks = res.multi_face_landmarks[0].landmark
    elif mp_mode == "tasks" and mp is not None:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        res = mp_model.detect(mp_img)
        if res.face_landmarks:
            landmarks = res.face_landmarks[0]

    if not landmarks:
        return {"backend": "mediapipe", "found": False}

    all_xs = [lm.x * w_img for lm in landmarks]
    all_ys = [lm.y * h_img for lm in landmarks]
    fx1 = max(0, int(round(min(all_xs))))
    fy1 = max(0, int(round(min(all_ys))))
    fx2 = min(w_img, int(round(max(all_xs))))
    fy2 = min(h_img, int(round(max(all_ys))))
    face_box = (fx1, fy1, max(1, fx2 - fx1), max(1, fy2 - fy1))

    eye_indices = RIGHT_EYE_LANDMARKS if eye_side == "right" else LEFT_EYE_LANDMARKS
    exs = [landmarks[idx].x * w_img for idx in eye_indices]
    eys = [landmarks[idx].y * h_img for idx in eye_indices]
    cx = (min(exs) + max(exs)) * 0.5
    cy = (min(eys) + max(eys)) * 0.5
    eye_w = max(12.0, max(exs) - min(exs))
    box_size = max(16.0, eye_w * float(scale_factor))
    return {
        "backend": "mediapipe",
        "found": True,
        "face_box": face_box,
        "raw_eye": (cx, cy, box_size),
    }


def _detect_eye_haar(
    gray: np.ndarray,
    eye_side: str,
    scale_factor: float,
) -> dict[str, Any]:
    """Fallback eye-region estimator from frontal face Haar bounding box."""
    face_cascade = load_face_cascade()
    if face_cascade is None:
        raise RuntimeError("Không tải được bộ dò khuôn mặt MediaPipe hoặc haarcascade_frontalface_default.xml.")

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.12,
        minNeighbors=5,
        minSize=(90, 90),
    )
    if len(faces) == 0:
        return {"backend": "haar", "found": False}

    fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    face_box = (int(fx), int(fy), int(fw), int(fh))
    cx = fx + (0.31 * fw if eye_side == "left" else 0.69 * fw)
    cy = fy + 0.37 * fh
    eye_w = max(12.0, 0.19 * fw)
    box_size = max(16.0, eye_w * float(scale_factor))
    return {
        "backend": "haar",
        "found": True,
        "face_box": face_box,
        "raw_eye": (float(cx), float(cy), float(box_size)),
    }


def _extract_eye_track_roi(
    frame_bgr: np.ndarray,
    eye_side: str,
    scale_factor: float = 1.65,
    use_clahe: bool = False,
) -> dict[str, Any]:
    """Track eye landmarks (MediaPipe primary / Haar fallback) with 5-frame hold & EMA."""
    assert cv2 is not None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    det = _detect_eye_mediapipe(frame_bgr, eye_side, scale_factor)
    if det is None:
        det = _detect_eye_haar(gray, eye_side, scale_factor)
    st.session_state["tracker_backend_used"] = det["backend"]

    face_box: tuple[int, int, int, int] | None = None
    ema_eye: tuple[float, float, float] | None = None

    if det["found"]:
        face_box = det["face_box"]
        raw_cx, raw_cy, raw_side = det["raw_eye"]
        st.session_state["last_face_box"] = face_box
        st.session_state["face_miss_count"] = 0
        st.session_state["face_status"] = "detected"

        prev_ema = st.session_state.get("ema_eye_box")
        if prev_ema is None or len(prev_ema) != 3:
            ema_eye = (float(raw_cx), float(raw_cy), float(raw_side))
        else:
            a = EYE_EMA_ALPHA
            ema_eye = (
                a * raw_cx + (1.0 - a) * prev_ema[0],
                a * raw_cy + (1.0 - a) * prev_ema[1],
                a * raw_side + (1.0 - a) * prev_ema[2],
            )
        st.session_state["ema_eye_box"] = ema_eye
    else:
        miss_count = int(st.session_state.get("face_miss_count", 0)) + 1
        st.session_state["face_miss_count"] = miss_count
        last_face = st.session_state.get("last_face_box")
        prev_ema = st.session_state.get("ema_eye_box")
        if (
            last_face is not None
            and prev_ema is not None
            and len(prev_ema) == 3
            and miss_count <= FACE_HOLD_MAX_FRAMES
        ):
            face_box = last_face
            ema_eye = prev_ema
            st.session_state["face_status"] = "holding"
        else:
            st.session_state["last_face_box"] = None
            st.session_state["ema_eye_box"] = None
            st.session_state["face_status"] = "missing"
            ema_eye = (w_img * 0.5, h_img * 0.5, float(min(h_img, w_img) // 5))

    x1, y1, x2, y2 = _clamp_square_crop(ema_eye[0], ema_eye[1], ema_eye[2], w_img, h_img)
    crop_gray = gray[y1:y2, x1:x2]
    if use_clahe:
        clahe = get_clahe()
        if clahe is not None:
            crop_gray = clahe.apply(crop_gray)
    eye_48 = cv2.resize(crop_gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.uint8)

    return {
        "frame_bgr": frame_bgr,
        "face_box": face_box,
        "eye_rect": (x1, y1, x2, y2),
        "eye_48": eye_48,
        "face_status": st.session_state["face_status"],
        "tracker_backend": det["backend"],
    }


def capture_eye_track_frame(
    eye_side: str = "right",
    source: str = "0",
    is_video: bool = False,
    frame_stride: int = 1,
    loop_video: bool = True,
    rotate_mode: str = "0",
    mirror: bool = False,
    scale_factor: float = 1.65,
    use_clahe: bool = False,
) -> dict[str, Any]:
    """Read frame from video (with stride & loop) or external camera/URL and extract centered eye ROI."""
    ready, err_msg = opencv_face_track_ready()
    if not ready or cv2 is None:
        raise WebcamDeviceError(err_msg)

    cap = st.session_state.get("webcam_cap")
    if cap is None or not cap.isOpened():
        release_webcam()
        cap = open_video_source(source, is_video=is_video)
        st.session_state["webcam_cap"] = cap
        get_shared_capture_holder()["cap"] = cap
        st.session_state["video_frame_started"] = False

    if is_video:
        if not st.session_state.get("video_frame_started", False):
            st.session_state["video_frame_started"] = True
        else:
            for _ in range(max(0, int(frame_stride) - 1)):
                if not cap.grab():
                    if loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        reset_eye_tracking_state()
                        break
                    raise VideoEndedSignal("Đã phát hết video demo.")

        ok, frame_bgr = cap.read()
        if (not ok or frame_bgr is None) and loop_video:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            reset_eye_tracking_state()
            ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise VideoEndedSignal("Đã phát hết video demo.")
    else:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise WebcamDeviceError("Không đọc được khung hình từ Camera ngoài / IP Webcam.")

    frame_bgr = _apply_frame_transform(frame_bgr, rotate_mode, mirror)
    return _extract_eye_track_roi(
        frame_bgr,
        eye_side=eye_side,
        scale_factor=scale_factor,
        use_clahe=use_clahe,
    )


def annotate_webcam_frame(
    frame_bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    eye_rect: tuple[int, int, int, int],
    pred: int | None,
) -> np.ndarray:
    """Draw thin blue face box and Green (AWAKE) / Red (SLEEPY) eye box, returning RGB frame."""
    if cv2 is None:
        return frame_bgr
    vis = frame_bgr.copy()

    if face_box is not None:
        fx, fy, fw, fh = face_box
        # Thin blue rectangle in BGR
        cv2.rectangle(vis, (fx, fy), (fx + fw, fy + fh), (246, 130, 59), 1)

    x1, y1, x2, y2 = eye_rect
    if pred == 0:
        eye_color = (94, 197, 34)  # Green BGR
        tag = "AWAKE"
    elif pred == 1:
        eye_color = (68, 68, 239)  # Red BGR
        tag = "SLEEPY"
    else:
        eye_color = (11, 158, 245)  # Amber fallback
        tag = "TRACKING"

    cv2.rectangle(vis, (x1, y1), (x2, y2), eye_color, 2)
    cv2.putText(
        vis,
        tag,
        (x1, max(18, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        eye_color,
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def preprocess_image_to_48x48(img: Image.Image) -> tuple[np.ndarray, bytes]:
    """Convert any PIL image to 48x48 grayscale uint8 array and raw 2304 bytes."""
    gray = img.convert("L").resize((48, 48), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    return arr, arr.tobytes()


def render_roi_with_border(gray_48x48: np.ndarray, pred: int, upscale: int = 5) -> Image.Image:
    """Render crisp upscaled 48x48 grayscale ROI framed by Awake/Sleepy status border."""
    pil_gray = Image.fromarray(gray_48x48, mode="L")
    enlarged = pil_gray.resize((48 * upscale, 48 * upscale), Image.Resampling.NEAREST).convert("RGB")
    border_color = (22, 163, 74) if pred == 0 else (220, 38, 38)
    return ImageOps.expand(enlarged, border=6, fill=border_color)


def find_class_subdirs(root_dir: Path) -> tuple[Path, Path] | None:
    """Find Awake and Sleepy subdirectories (case-insensitive), also checking root/test."""
    if not root_dir.exists() or not root_dir.is_dir():
        return None

    candidates = [root_dir]
    test_sub = root_dir / "test"
    if test_sub.exists() and test_sub.is_dir():
        candidates.append(test_sub)

    for cand in candidates:
        subdirs = {p.name.lower(): p for p in cand.iterdir() if p.is_dir()}
        if "awake" in subdirs and "sleepy" in subdirs:
            return subdirs["awake"], subdirs["sleepy"]
    return None


def _extract_subject_id(filename: str) -> str | None:
    """Extract MRL Eye subject code (e.g., 's0001') when present in filename."""
    stem = Path(filename).stem
    match = re.match(r"^(s\d+)(?:_|$)", stem, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


def infer_label_from_filename(filename: str) -> tuple[int | None, str | None]:
    """Infer (label, subject_id) from filename keywords or MRL Eye naming parts[4]."""
    name_lower = Path(filename).name.lower()
    subject_id = _extract_subject_id(filename)
    if "awake" in name_lower:
        return 0, subject_id
    if "sleepy" in name_lower:
        return 1, subject_id

    parts = Path(filename).stem.split("_")
    if len(parts) >= 5 and parts[4] in ("0", "1"):
        # MRL Eye: eye_state parts[4] == '1' -> open (Awake 0), '0' -> closed (Sleepy 1)
        return (0 if parts[4] == "1" else 1), subject_id
    return None, subject_id


def _sample_diverse_files(files: list[Path], max_count: int, seed: int = 42) -> list[Path]:
    """Deterministically stratify across subjects (or shuffle all) with fixed seed=42."""
    sorted_files = sorted(files, key=lambda p: p.name)
    rng = random.Random(seed)

    groups: dict[str, list[Path]] = {}
    for p in sorted_files:
        key = _extract_subject_id(p.name) or p.stem
        groups.setdefault(key, []).append(p)

    # Multi-subject stratified round-robin when subject IDs (s0001..s0037) exist
    subj_keys = [k for k in groups if re.match(r"^s\d+$", k)]
    if len(subj_keys) > 1 and max_count > 0:
        keys = sorted(groups.keys())
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(groups[k])

        selected: list[Path] = []
        idx = 0
        while len(selected) < max_count:
            progressed = False
            for k in keys:
                bucket = groups[k]
                if idx < len(bucket):
                    selected.append(bucket[idx])
                    progressed = True
                    if len(selected) >= max_count:
                        break
            if not progressed:
                break
            idx += 1
        rng.shuffle(selected)
        return selected

    shuffled = list(sorted_files)
    rng.shuffle(shuffled)
    return shuffled[:max_count] if max_count > 0 else shuffled


@st.cache_data(show_spinner=False)
def preview_dir_sample_stats(dir_path_str: str, max_per_class: int) -> dict[str, Any] | None:
    """Quickly preview sampled image count and distinct subject count without decoding pixels."""
    found = find_class_subdirs(Path(dir_path_str))
    if found is None:
        return None
    awake_dir, sleepy_dir = found
    chosen_all: list[Path] = []
    total_avail = 0
    for class_dir in (awake_dir, sleepy_dir):
        files = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        total_avail += len(files)
        chosen_all.extend(_sample_diverse_files(files, max_per_class, seed=42))
    subjects = {s for p in chosen_all if (s := _extract_subject_id(p.name))}
    return {
        "total_available": total_avail,
        "n_selected": len(chosen_all),
        "n_subjects": len(subjects),
    }


def load_images_from_dir(root_dir: Path, max_per_class: int) -> list[dict[str, Any]]:
    found = find_class_subdirs(root_dir)
    if found is None:
        raise FileNotFoundError(
            f"Không tìm thấy 2 thư mục con 'Awake' và 'Sleepy' bên trong '{root_dir}'."
        )

    awake_dir, sleepy_dir = found
    samples: list[dict[str, Any]] = []

    for label, class_dir in ((0, awake_dir), (1, sleepy_dir)):
        all_files = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        chosen_files = _sample_diverse_files(all_files, max_per_class, seed=42)
        for path in chosen_files:
            with Image.open(path) as img:
                _, raw_bytes = preprocess_image_to_48x48(img)
            samples.append(
                {
                    "filename": f"{class_dir.name}/{path.name}",
                    "true_label": label,
                    "subject_id": _extract_subject_id(path.name),
                    "bytes": raw_bytes,
                }
            )

    if not samples:
        raise ValueError("Không tìm thấy file ảnh hợp lệ nào trong thư mục Awake / Sleepy.")
    random.Random(42).shuffle(samples)
    return samples


def load_images_from_uploads(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for uf in uploaded_files:
        true_label, subject_id = infer_label_from_filename(uf.name)

        with Image.open(uf) as img:
            _, raw_bytes = preprocess_image_to_48x48(img)
        samples.append(
            {
                "filename": uf.name,
                "true_label": true_label,
                "subject_id": subject_id,
                "bytes": raw_bytes,
            }
        )
    return samples


def generate_synthetic_images(count: int = 30) -> list[dict[str, Any]]:
    """Create deterministic synthetic 48x48 eye-like patterns for quick speed/RAM checks."""
    rng = np.random.default_rng(42)
    yy, xx = np.ogrid[:48, :48]
    samples: list[dict[str, Any]] = []

    for i in range(count):
        base = rng.normal(loc=125.0, scale=18.0, size=(48, 48))
        if i % 2 == 0:
            pupil = ((xx - 24) ** 2 + (yy - 24) ** 2) <= 64
            iris = ((xx - 24) ** 2 + (yy - 24) ** 2) <= 130
            base[iris] += 45.0
            base[pupil] -= 95.0
        else:
            slit = (np.abs(yy - 25) <= 2) & (np.abs(xx - 24) <= 14)
            base[slit] -= 85.0

        arr = np.clip(base, 0, 255).astype(np.uint8)
        samples.append(
            {
                "filename": f"synthetic_{i:03d}.png",
                "true_label": None,
                "bytes": arr.tobytes(),
            }
        )
    return samples


def run_model_benchmark(
    client: ESP32DMSClient,
    model_id: int,
    model_label: str,
    samples: list[dict[str, Any]],
    progress_bar: Any,
    status_box: Any,
    progress_offset: float,
    progress_span: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    status_box.info(f"Đang nạp mô hình **{model_label}** lên ESP32-CAM (`CMD 0x01`)...")
    switch_info = client.switch_model(model_id)

    rows: list[dict[str, Any]] = []
    total = len(samples)
    for idx, sample in enumerate(samples):
        resp = client.infer_image(sample["bytes"])
        probs = resp.get("probs", [0.0, 0.0])
        lat_us = int(resp.get("latency_us", 0))
        rows.append(
            {
                "model": model_label,
                "model_id": model_id,
                "sample_idx": idx,
                "filename": sample["filename"],
                "true_label": sample["true_label"],
                "pred": int(resp["pred"]),
                "prob_awake": float(probs[0]),
                "prob_sleepy": float(probs[1]),
                "latency_us": lat_us,
                "latency_ms": lat_us / 1000.0,
                "arena_bytes": int(resp.get("arena_bytes", switch_info.get("arena_bytes", 0))),
                "arena_loc": str(resp.get("arena_loc", switch_info.get("arena_loc", "N/A"))),
                "flash_bytes": int(resp.get("flash_bytes", switch_info.get("flash_bytes", 0))),
                "free_sram": int(resp.get("free_sram", 0)),
                "free_psram": int(resp.get("free_psram", 0)),
            }
        )
        frac = progress_offset + progress_span * ((idx + 1) / total)
        progress_bar.progress(min(1.0, frac))
        if (idx + 1) % 5 == 0 or idx + 1 == total:
            status_box.info(
                f"[{model_label}] Đã suy luận {idx + 1}/{total} ảnh "
                f"(latency gần nhất: {lat_us / 1000.0:.2f} ms)"
            )
    return rows, switch_info


def summarize_model_metrics(df: pd.DataFrame) -> dict[str, Any]:
    lat_ms = df["latency_ms"].to_numpy(dtype=float)
    mean_ms = float(np.mean(lat_ms))
    min_ms = float(np.min(lat_ms))
    max_ms = float(np.max(lat_ms))
    p95_ms = float(np.percentile(lat_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    flash_bytes = int(df["flash_bytes"].iloc[0])
    arena_bytes = int(df["arena_bytes"].iloc[0])
    arena_loc = str(df["arena_loc"].iloc[0])

    labeled = df[df["true_label"].notna()]
    has_labels = len(labeled) == len(df) and len(df) > 0
    acc_pct: float | None = None
    f1_pct: float | None = None
    cm: np.ndarray | None = None
    if has_labels:
        y_true = labeled["true_label"].astype(int).to_numpy()
        y_pred = labeled["pred"].astype(int).to_numpy()
        acc_pct = float(accuracy_score(y_true, y_pred) * 100.0)
        f1_pct = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "n_samples": len(df),
        "flash_bytes": flash_bytes,
        "flash_kb": flash_bytes / 1024.0,
        "arena_bytes": arena_bytes,
        "arena_kb": arena_bytes / 1024.0,
        "arena_loc": arena_loc,
        "mean_ms": mean_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "p95_ms": p95_ms,
        "fps": fps,
        "has_labels": has_labels,
        "acc_pct": acc_pct,
        "f1_pct": f1_pct,
        "cm": cm,
    }


def create_benchmark_figure(
    s_base: dict[str, Any],
    s_prun: dict[str, Any],
    speedup: float,
    compression_ratio: float,
) -> plt.Figure:
    """Create 300-DPI 3-subplot comparison chart for final project report."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=300)
    labels = ["Baseline Int8", "Pruned Int8"]
    colors = ["#475569", "#16a34a"]

    lat_vals = [s_base["mean_ms"], s_prun["mean_ms"]]
    bars1 = axes[0].bar(labels, lat_vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.8)
    axes[0].set_title(f"Độ trễ suy luận TB (Speedup {speedup:.2f}×)", fontweight="bold")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylim(0, max(lat_vals) * 1.22 if max(lat_vals) > 0 else 10)
    for bar, val in zip(bars1, lat_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(lat_vals) * 0.025,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    fps_vals = [s_base["fps"], s_prun["fps"]]
    bars2 = axes[1].bar(labels, fps_vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.8)
    axes[1].set_title("Thông lượng suy luận (FPS)", fontweight="bold")
    axes[1].set_ylabel("Frames / giây (FPS)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_ylim(0, max(fps_vals) * 1.22 if max(fps_vals) > 0 else 10)
    for bar, val in zip(bars2, fps_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(fps_vals) * 0.025,
            f"{val:.1f} FPS",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    flash_vals = [s_base["flash_kb"], s_prun["flash_kb"]]
    arena_vals = [s_base["arena_kb"], s_prun["arena_kb"]]
    totals = [f + a for f, a in zip(flash_vals, arena_vals)]
    locs = [s_base["arena_loc"], s_prun["arena_loc"]]

    axes[2].bar(labels, flash_vals, label="Model Flash (KB)", color="#2563eb", width=0.52, edgecolor="#1e293b", linewidth=0.8)
    axes[2].bar(
        labels,
        arena_vals,
        bottom=flash_vals,
        label="Tensor Arena RAM (KB)",
        color="#f59e0b",
        width=0.52,
        edgecolor="#1e293b",
        linewidth=0.8,
    )
    axes[2].set_title(f"Bộ nhớ Flash + Arena RAM (Nén Flash {compression_ratio:.1f}×)", fontweight="bold")
    axes[2].set_ylabel("Dung lượng (KB)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].set_ylim(0, max(totals) * 1.26 if max(totals) > 0 else 100)
    axes[2].legend(loc="upper right", fontsize=8.5, frameon=True)

    for idx, (f_kb, a_kb, tot, loc) in enumerate(zip(flash_vals, arena_vals, totals, locs)):
        axes[2].text(
            idx,
            tot + max(totals) * 0.025,
            f"Tổng: {tot:.1f} KB\n({f_kb:.1f} + {a_kb:.1f} {loc})",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.5,
        )

    fig.suptitle(
        "So sánh hiệu năng thực tế trên phần cứng ESP32-CAM (Baseline Int8 vs. Pruned Int8)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    return fig


def create_cm_figure(s_base: dict[str, Any], s_prun: dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=200)
    specs = [
        (s_base["cm"], f"Baseline Int8 (Acc = {s_base['acc_pct']:.2f}%)"),
        (s_prun["cm"], f"Pruned Int8 (Acc = {s_prun['acc_pct']:.2f}%)"),
    ]
    class_names = ["Awake (0)", "Sleepy (1)"]

    for ax, (cm, title) in zip(axes, specs):
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Nhãn dự đoán", fontweight="bold")
        ax.set_ylabel("Nhãn thực tế", fontweight="bold")

        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / row_sums[i, 0] * 100.0
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold",
                )
    plt.tight_layout()
    return fig


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def render_sidebar(client: ESP32DMSClient) -> None:
    with st.sidebar:
        st.header("🔌 Kết nối ESP32-CAM")

        col_scan, col_info = st.columns([3, 1])
        ports = client.list_ports()
        port_options = [p[0] for p in ports]
        port_labels = {p[0]: f"{p[0]} — {p[1]}" for p in ports}

        with col_info:
            if st.button("🔄", help="Quét lại cổng COM"):
                st.rerun()

        if client.is_connected and st.session_state.get("sys_info") is None:
            try:
                st.session_state["sys_info"] = client.get_system_info(retry=1)
                st.session_state["selected_model_id"] = int(
                    st.session_state["sys_info"].get("model_id", ESP32DMSClient.MODEL_PRUNED)
                )
            except (ConnectionError, serial.SerialException, OSError):
                client.disconnect()
            except Exception:
                pass

        with col_scan:
            if port_options:
                port_idx = port_options.index(client.port_name) if client.is_connected and client.port_name in port_options else 0
                selected_port = st.selectbox(
                    "Cổng COM",
                    options=port_options,
                    index=port_idx,
                    format_func=lambda x: port_labels.get(x, x),
                )
            else:
                selected_port = st.text_input("Nhập cổng COM thủ công", value="COM3")

        cur_baud = client.baudrate if client.is_connected else st.session_state["selected_baudrate"]
        selected_baud = st.selectbox(
            "Baudrate UART",
            options=[460800, 230400, 115200],
            index=[460800, 230400, 115200].index(
                cur_baud if cur_baud in (460800, 230400, 115200) else 460800
            ),
            disabled=client.is_connected,
        )
        st.session_state["selected_baudrate"] = int(selected_baud)

        col_conn, col_disc = st.columns(2)
        with col_conn:
            if st.button("Kết nối", type="primary", use_container_width=True, disabled=client.is_connected):
                try:
                    with st.spinner("Đang kết nối & chờ ESP32-CAM khởi động (2s)..."):
                        client.connect(selected_port, baudrate=int(selected_baud))
                        st.session_state["sys_info"] = client.get_system_info(retry=1)
                    st.session_state["selected_model_id"] = int(
                        st.session_state["sys_info"].get("model_id", ESP32DMSClient.MODEL_PRUNED)
                    )
                    st.success(f"Đã kết nối {selected_port} @ {selected_baud}")
                    st.rerun()
                except Exception as exc:
                    client.disconnect()
                    err_text = str(exc)
                    if "Access is denied" in err_text or "PermissionError" in err_text:
                        st.error(
                            f"Lỗi kết nối `{selected_port}`: Cổng đang bị chiếm (`Access is denied`). "
                            "Hãy đóng Terminal đang chạy `idf.py monitor` / Arduino / Serial Monitor nếu có, "
                            "hoặc bấm `Ctrl+C` trong terminal đang chạy Streamlit rồi mở lại `streamlit run dashboard/app.py`."
                        )
                    else:
                        st.error(f"Lỗi kết nối: {exc}")

        with col_disc:
            if st.button("Ngắt kết nối", use_container_width=True, disabled=not client.is_connected):
                st.session_state["live_running"] = False
                release_webcam()
                client.disconnect()
                st.rerun()

        if client.is_connected:
            st.success(f"Trạng thái: **Đang kết nối** (`{client.port_name}` @ `{client.baudrate}`)")
        else:
            st.warning("Trạng thái: **Chưa kết nối**")

        st.divider()
        st.subheader("🧠 Điều khiển Mô hình TFLM")

        model_choice = st.radio(
            "Chọn mô hình suy luận",
            options=[ESP32DMSClient.MODEL_PRUNED, ESP32DMSClient.MODEL_BASELINE],
            index=0 if st.session_state["selected_model_id"] == ESP32DMSClient.MODEL_PRUNED else 1,
            format_func=lambda m: (
                "Pruned Int8 (14.8 KB — SRAM)" if m == ESP32DMSClient.MODEL_PRUNED
                else "Baseline Int8 (249.1 KB — PSRAM/SRAM)"
            ),
            disabled=not client.is_connected or st.session_state["live_running"],
        )

        col_sw, col_sys = st.columns(2)
        with col_sw:
            if st.button(
                "Nạp Model",
                use_container_width=True,
                disabled=not client.is_connected or st.session_state["live_running"],
            ):
                try:
                    res = client.switch_model(model_choice)
                    st.session_state["selected_model_id"] = model_choice
                    st.session_state["sys_info"] = client.get_system_info(retry=1)
                    st.success(
                        f"Đã nạp `{res['model']}` — Arena {res['arena_bytes']/1024:.1f} KB ({res['arena_loc']})"
                    )
                except Exception as exc:
                    st.error(f"Lỗi chuyển model: {exc}")

        with col_sys:
            if st.button(
                "System Info",
                use_container_width=True,
                disabled=not client.is_connected or st.session_state["live_running"],
            ):
                try:
                    st.session_state["sys_info"] = client.get_system_info(retry=1)
                except Exception as exc:
                    st.error(f"Lỗi đọc System Info: {exc}")

        sys_info = st.session_state.get("sys_info")
        if sys_info:
            st.caption(
                f"CPU: **{sys_info.get('cpu_mhz', '?')} MHz** | "
                f"Camera: **{'OK' if sys_info.get('camera_ready') else 'OFF'}**\n\n"
                f"Model: **{str(sys_info.get('model', '?')).upper()}** | "
                f"Arena: **{sys_info.get('arena_bytes', 0)/1024:.1f} KB ({sys_info.get('arena_loc', '?')})**"
            )


def render_tab_live(client: ESP32DMSClient) -> None:
    st.subheader("📷 Live Demo Giám sát Tài xế")

    if not client.is_connected:
        st.info("Hãy kết nối cổng COM của ESP32-CAM ở thanh bên (Sidebar) để chạy Live Demo.")
        return

    source_options = {
        "video_demo": "1. Video Demo có sẵn (.mp4/.avi/.mov) → ESP32-CAM (CMD 0x02)",
        "ext_cam": "2. Camera điện thoại / Webcam ngoài (Iriun, DroidCam, IP Webcam) → ESP32-CAM (CMD 0x02)",
        "esp32_cam": "3. ESP32-CAM OV2640 trực tiếp (Center Crop 1:1 — CMD 0x03)",
    }
    mode_keys = list(source_options.keys())
    cur_mode = st.session_state.get("live_source_mode", "video_demo")
    if cur_mode not in mode_keys:
        cur_mode = "video_demo"
        st.session_state["live_source_mode"] = cur_mode

    selected_source = st.radio(
        "Nguồn ảnh suy luận thời gian thực",
        options=mode_keys,
        index=mode_keys.index(cur_mode),
        format_func=lambda k: source_options[k],
        horizontal=False,
        disabled=st.session_state["live_running"],
    )
    if selected_source != st.session_state["live_source_mode"]:
        st.session_state["live_source_mode"] = selected_source
        st.session_state["live_info_msg"] = ""
        release_webcam()

    cv_ok, cv_err = opencv_face_track_ready()
    active_source = ""
    is_video_mode = selected_source == "video_demo"
    video_ready = True

    if selected_source in ("video_demo", "ext_cam"):
        mp_mode = mediapipe_tracker_mode()
        col_eye_opt, col_track_tip = st.columns([1.2, 2.8])
        with col_eye_opt:
            chosen_eye = st.radio(
                "Vùng mắt cần bám",
                options=["right", "left"],
                index=0 if st.session_state["eye_side"] == "right" else 1,
                format_func=lambda s: "Mắt phải (mặc định)" if s == "right" else "Mắt trái",
                horizontal=True,
            )
            if chosen_eye != st.session_state["eye_side"]:
                st.session_state["eye_side"] = chosen_eye
                st.session_state["ema_eye_box"] = None
        with col_track_tip:
            if not cv_ok:
                st.warning(cv_err)
            elif mp_mode == "none":
                st.warning(
                    "Chưa cài `mediapipe` — đang tự động dự phòng bằng **Haar Cascade** "
                    "(`haarcascade_frontalface_default.xml`). Cài đặt để bám mắt chính tâm: `pip install mediapipe`."
                )
            else:
                st.info(
                    "Pipeline: **MediaPipe Face Mesh** (giữ hộp mặt 5 frame) "
                    "→ **Cắt ô vuông đồng tâm mắt** (EMA `α=0.5`, loại bỏ lông mày) "
                    "→ **48×48** gửi xuống **ESP32-CAM** (`CMD 0x02`)."
                )

        c_rot, c_scale, c_mir, c_clahe = st.columns([1.25, 1.45, 0.75, 0.75])
        with c_rot:
            rot_keys = list(ROTATE_OPTIONS.keys())
            cur_rot = st.session_state.get("rotate_mode", "0")
            if cur_rot not in rot_keys:
                cur_rot = "0"
            chosen_rot = st.selectbox(
                "Xoay khung hình",
                options=rot_keys,
                index=rot_keys.index(cur_rot),
                format_func=lambda k: ROTATE_OPTIONS[k],
            )
            if chosen_rot != st.session_state["rotate_mode"]:
                st.session_state["rotate_mode"] = chosen_rot
                reset_eye_tracking_state()

        with c_scale:
            scale_val = st.slider(
                "Hệ số khung cắt mắt",
                min_value=1.3,
                max_value=2.2,
                value=float(st.session_state.get("eye_scale_factor", 1.65)),
                step=0.05,
                help="Tăng/giảm độ rộng ô vuông cắt quanh 1 con mắt theo bề rộng landmark mắt (mặc định 1.65).",
            )
            st.session_state["eye_scale_factor"] = float(scale_val)

        with c_mir:
            st.write("")
            mirror_val = st.checkbox(
                "Lật ngang (Mirror)",
                value=bool(st.session_state.get("mirror_frame", False)),
            )
            if mirror_val != st.session_state["mirror_frame"]:
                st.session_state["mirror_frame"] = bool(mirror_val)
                reset_eye_tracking_state()

        with c_clahe:
            st.write("")
            clahe_val = st.checkbox(
                "Bật CLAHE",
                value=bool(st.session_state.get("use_clahe", False)),
                help="Mặc định Tắt để giữ sắc độ tự nhiên, tránh làm tối bóng hốc mắt.",
            )
            st.session_state["use_clahe"] = bool(clahe_val)

    if selected_source == "video_demo":
        c_vid_method, c_stride, c_loop = st.columns([1.4, 1.8, 0.8])
        with c_vid_method:
            vid_method = st.radio(
                "Cách nạp video",
                options=["upload", "path"],
                index=0 if st.session_state["video_input_method"] == "upload" else 1,
                format_func=lambda m: "Upload file video" if m == "upload" else "Đường dẫn file cục bộ",
                horizontal=True,
                disabled=st.session_state["live_running"],
            )
            if vid_method != st.session_state["video_input_method"]:
                st.session_state["video_input_method"] = vid_method
                release_webcam()

        with c_stride:
            stride_val = st.slider(
                "Bước nhảy khung hình (Frame Stride)",
                min_value=1,
                max_value=15,
                value=int(st.session_state["video_stride"]),
                help="Bỏ qua frame trung gian của video 30 FPS để khớp tốc độ suy luận thực (~4–5 FPS) của ESP32-CAM.",
            )
            st.session_state["video_stride"] = int(stride_val)

        with c_loop:
            st.write("")
            loop_val = st.checkbox(
                "Lặp lại video (Loop)",
                value=bool(st.session_state["video_loop"]),
            )
            st.session_state["video_loop"] = bool(loop_val)

        if st.session_state["video_input_method"] == "upload":
            uploaded_vid = st.file_uploader(
                "Chọn file video demo (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov", "mkv"],
                disabled=st.session_state["live_running"],
            )
            if uploaded_vid is not None:
                vid_sig = f"{uploaded_vid.name}:{uploaded_vid.size}"
                if st.session_state.get("live_video_sig") != vid_sig:
                    suffix = Path(uploaded_vid.name).suffix or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_vid.getvalue())
                        st.session_state["live_video_path"] = tmp.name
                    st.session_state["live_video_sig"] = vid_sig
                    release_webcam()
                active_source = st.session_state["live_video_path"]
            else:
                if st.session_state["live_running"] and st.session_state.get("live_video_path"):
                    active_source = st.session_state["live_video_path"]
                else:
                    if st.session_state.get("live_video_path"):
                        st.session_state["live_video_path"] = ""
                        st.session_state["live_video_sig"] = ""
                        release_webcam()
                    video_ready = False
        else:
            local_vid_path = st.text_input(
                "Đường dẫn file video trên máy",
                value=st.session_state["video_local_path"],
                placeholder=r"Ví dụ: D:\Videos\driver_demo.mp4",
                disabled=st.session_state["live_running"],
            )
            if local_vid_path.strip() != st.session_state["video_local_path"]:
                st.session_state["video_local_path"] = local_vid_path.strip()
                release_webcam()
            active_source = st.session_state["video_local_path"]
            if not active_source:
                video_ready = False

    elif selected_source == "ext_cam":
        ext_input = st.text_input(
            "Nguồn Camera ngoài / Điện thoại (Index `0`, `1` cho Iriun/DroidCam Client/OBS hoặc URL MJPEG)",
            value=st.session_state["ext_cam_source"],
            placeholder="Ví dụ: http://192.168.1.11:4747/video  hoặc  0",
            disabled=st.session_state["live_running"],
        )
        st.caption(
            "💡 Với **DroidCam trên iPhone**, app chỉ cho phép **1 kết nối video cùng lúc**: "
            "hãy đóng tab Chrome/Edge đang mở `.../video` (hoặc tắt DroidCam PC Client / OBS) rồi mới bấm **▶ Bật Live Inference**."
        )
        if ext_input.strip() != st.session_state["ext_cam_source"]:
            st.session_state["ext_cam_source"] = ext_input.strip() or "0"
            release_webcam()
        active_source = st.session_state["ext_cam_source"]

    else:
        st.info(
            "💡 **Hướng dẫn đặt mắt:** Tập MRL Eye chỉ chứa ảnh cận cảnh **1 con mắt**. "
            "Hãy đưa **1 bên mắt sát chính giữa ống kính ESP32-CAM (~10–15 cm)** để khớp khung Crop 1:1 48×48."
        )
        sys_info = st.session_state.get("sys_info")
        if sys_info and not sys_info.get("camera_ready", True):
            st.warning(
                "ESP32-CAM báo `camera_ready = false` (không phát hiện module camera OV2640). "
                "Hãy dùng chế độ **Video Demo có sẵn** hoặc **Camera điện thoại / Webcam ngoài**."
            )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.2, 2.2])
    source_blocked = (
        (selected_source in ("video_demo", "ext_cam") and not cv_ok)
        or (selected_source == "video_demo" and not video_ready)
    )

    with ctrl_col1:
        if st.button(
            "▶ Bật Live Inference",
            type="primary",
            use_container_width=True,
            disabled=st.session_state["live_running"] or source_blocked,
        ):
            st.session_state["live_running"] = True
            st.session_state["sleepy_streak"] = 0
            st.session_state["dropped_frames"] = 0
            st.session_state["live_last_warn"] = ""
            st.session_state["live_info_msg"] = ""
            release_webcam()
            st.rerun()

    with ctrl_col2:
        if st.button(
            "⏹ Dừng Live",
            use_container_width=True,
            disabled=not st.session_state["live_running"],
        ):
            st.session_state["live_running"] = False
            st.session_state["live_last_warn"] = ""
            st.session_state["live_info_msg"] = ""
            release_webcam()
            st.rerun()

    with ctrl_col3:
        streak_threshold = st.slider(
            "Ngưỡng cảnh báo buồn ngủ liên tiếp (K khung hình)",
            min_value=1,
            max_value=15,
            value=3,
        )

    if selected_source == "video_demo" and not video_ready:
        st.caption("Hãy upload một file video `.mp4/.avi/.mov` hoặc nhập đường dẫn file cục bộ rồi nhấn **▶ Bật Live Inference**.")

    if st.session_state["live_running"]:
        if selected_source == "esp32_cam":
            try:
                res = client.capture_live()
                img_arr = client.decode_img_b64(res["img_b64"])
                st.session_state["live_last_res"] = res
                st.session_state["live_last_img"] = img_arr
                st.session_state["live_last_webcam_preview"] = None
                st.session_state["live_last_warn"] = ""

                if int(res["pred"]) == 1:
                    st.session_state["sleepy_streak"] += 1
                else:
                    st.session_state["sleepy_streak"] = 0

                lat_ms = float(res["latency_us"]) / 1000.0
                st.session_state["live_history"].append(
                    {"frame": len(st.session_state["live_history"]) + 1, "latency_ms": lat_ms}
                )
                st.session_state["live_history"] = st.session_state["live_history"][-50:]
            except (ConnectionError, serial.SerialException) as exc:
                st.session_state["live_running"] = False
                release_webcam()
                st.error(f"Mất kết nối Serial, đã dừng Live Demo: {exc}")
            except (ESP32ProtocolError, TimeoutError, ValueError, RuntimeError) as exc:
                st.session_state["dropped_frames"] += 1
                st.session_state["live_last_warn"] = f"Frame bị bỏ qua ({exc})"
        else:
            track_data: dict[str, Any] | None = None
            try:
                track_data = capture_eye_track_frame(
                    eye_side=st.session_state["eye_side"],
                    source=active_source,
                    is_video=is_video_mode,
                    frame_stride=int(st.session_state["video_stride"]),
                    loop_video=bool(st.session_state["video_loop"]),
                    rotate_mode=str(st.session_state["rotate_mode"]),
                    mirror=bool(st.session_state["mirror_frame"]),
                    scale_factor=float(st.session_state["eye_scale_factor"]),
                    use_clahe=bool(st.session_state["use_clahe"]),
                )
                res = client.infer_image(track_data["eye_48"].tobytes())
                pred_val = int(res["pred"])

                preview_rgb = annotate_webcam_frame(
                    track_data["frame_bgr"],
                    track_data["face_box"],
                    track_data["eye_rect"],
                    pred_val,
                )
                st.session_state["live_last_res"] = res
                st.session_state["live_last_img"] = track_data["eye_48"]
                st.session_state["live_last_webcam_preview"] = preview_rgb
                st.session_state["live_last_warn"] = ""

                if pred_val == 1:
                    st.session_state["sleepy_streak"] += 1
                else:
                    st.session_state["sleepy_streak"] = 0

                lat_ms = float(res["latency_us"]) / 1000.0
                st.session_state["live_history"].append(
                    {"frame": len(st.session_state["live_history"]) + 1, "latency_ms": lat_ms}
                )
                st.session_state["live_history"] = st.session_state["live_history"][-50:]
            except VideoEndedSignal as msg:
                st.session_state["live_running"] = False
                st.session_state["live_last_warn"] = ""
                st.session_state["live_info_msg"] = str(msg)
                release_webcam()
            except WebcamDeviceError as exc:
                st.session_state["live_running"] = False
                st.session_state["live_last_warn"] = ""
                release_webcam()
                st.error(f"Cảnh báo nguồn Camera / Video: {exc}")
            except (ConnectionError, serial.SerialException) as exc:
                st.session_state["live_running"] = False
                release_webcam()
                st.error(f"Mất kết nối Serial, đã dừng Live Demo: {exc}")
            except (ESP32ProtocolError, TimeoutError, ValueError, RuntimeError) as exc:
                st.session_state["dropped_frames"] += 1
                st.session_state["live_last_warn"] = f"Frame bị bỏ qua ({exc})"
                if track_data is not None:
                    st.session_state["live_last_webcam_preview"] = annotate_webcam_frame(
                        track_data["frame_bgr"],
                        track_data["face_box"],
                        track_data["eye_rect"],
                        None,
                    )
                    st.session_state["live_last_img"] = track_data["eye_48"]

    if st.session_state.get("live_info_msg"):
        st.info(f"ℹ️ {st.session_state['live_info_msg']}")

    if st.session_state.get("live_last_warn"):
        st.warning(
            f"⚠️ {st.session_state['live_last_warn']} | Tổng frame rớt: **{st.session_state['dropped_frames']}**"
        )

    last_res = st.session_state.get("live_last_res")
    last_img = st.session_state.get("live_last_img")

    if last_res is not None and last_img is not None:
        pred = int(last_res["pred"])
        probs = last_res.get("probs", [0.0, 0.0])
        conf_pct = max(float(probs[0]), float(probs[1])) * 100.0
        lat_ms = float(last_res["latency_us"]) / 1000.0
        fps = 1000.0 / lat_ms if lat_ms > 0 else 0.0
        arena_kb = float(last_res.get("arena_bytes", 0)) / 1024.0
        arena_loc = str(last_res.get("arena_loc", "?"))
        model_name = str(last_res.get("model", "?")).upper()
        streak = int(st.session_state["sleepy_streak"])
        dropped = int(st.session_state["dropped_frames"])

        if streak >= streak_threshold:
            st.markdown(
                f"""
                <div style="background:#dc2626;color:white;padding:16px 20px;border-radius:10px;
                            font-size:21px;font-weight:800;text-align:center;margin-bottom:14px;
                            letter-spacing:0.4px;box-shadow:0 4px 14px rgba(220,38,38,0.4);">
                    ⚠️ CẢNH BÁO: TÀI XẾ BUỒN NGỦ! ({streak}/{streak_threshold} khung hình liên tiếp)
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_cam, col_kpi = st.columns([1, 1.5], gap="large")
        with col_cam:
            webcam_prev = st.session_state.get("live_last_webcam_preview")
            if selected_source in ("video_demo", "ext_cam") and webcam_prev is not None:
                prev_caption = (
                    "Video Demo (Xanh dương: Mặt | Xanh lá: AWAKE | Đỏ: SLEEPY)"
                    if selected_source == "video_demo"
                    else "Camera ngoài / Điện thoại (Xanh dương: Mặt | Xanh lá: AWAKE | Đỏ: SLEEPY)"
                )
                st.image(webcam_prev, caption=prev_caption, use_container_width=True)

                roi_col, badge_col = st.columns([1, 1.6])
                with roi_col:
                    framed_roi = render_roi_with_border(last_img, pred, upscale=4)
                    st.image(framed_roi, caption="ROI 48×48 gửi ESP32-CAM", use_container_width=True)
                with badge_col:
                    if pred == 0:
                        st.success(f"**{CLASS_LABELS[0]}**\n\nXác suất Awake: **{probs[0]*100:.1f}%**")
                    else:
                        st.error(f"**{CLASS_LABELS[1]}**\n\nXác suất Sleepy: **{probs[1]*100:.1f}%**")
                    face_status = st.session_state.get("face_status", "missing")
                    backend_used = st.session_state.get("tracker_backend_used", "haar")
                    backend_lbl = "MediaPipe" if backend_used == "mediapipe" else "Haar"
                    if face_status == "detected":
                        status_txt = f"Đang thấy mặt ({backend_lbl})"
                    elif face_status == "holding":
                        miss_n = int(st.session_state.get("face_miss_count", 1))
                        status_txt = f"Giữ khung tạm ({miss_n}/{FACE_HOLD_MAX_FRAMES})"
                    else:
                        status_txt = "Chưa thấy khuôn mặt"
                    st.caption(f"Bám mặt: **{status_txt}**")
            else:
                framed_roi = render_roi_with_border(last_img, pred, upscale=6)
                st.image(framed_roi, caption="Vùng ROI 48×48 từ OV2640 (Center Crop 1:1)", use_container_width=True)
                if pred == 0:
                    st.success(f"**TRẠNG THÁI: {CLASS_LABELS[0]}** — Awake: {probs[0]*100:.1f}%")
                else:
                    st.error(f"**TRẠNG THÁI: {CLASS_LABELS[1]}** — Sleepy: {probs[1]*100:.1f}%")

        with col_kpi:
            m1, m2, m3 = st.columns(3)
            m1.metric("Model đang chạy", f"{model_name} INT8")
            m2.metric("Độ trễ suy luận", f"{lat_ms:.2f} ms")
            m3.metric("Tốc độ suy luận", f"{fps:.1f} FPS")

            m4, m5, m6 = st.columns(3)
            m4.metric("Độ tin cậy", f"{conf_pct:.1f}%")
            m5.metric("Tensor Arena RAM", f"{arena_kb:.1f} KB ({arena_loc})")
            m6.metric("Chuỗi SLEEPY", f"{streak} / {streak_threshold}", f"Rớt: {dropped}" if dropped > 0 else "Ổn định")

        # Full-width latency chart placed cleanly below both columns to avoid overlapping
        hist = st.session_state["live_history"]
        if hist:
            st.divider()
            st.markdown("### 📈 Độ trễ 50 khung hình gần nhất (ms)")
            df_hist = pd.DataFrame(hist)
            st.line_chart(df_hist.set_index("frame")[["latency_ms"]], height=220, use_container_width=True)
    else:
        st.caption("Nhấn **▶ Bật Live Inference** để bắt đầu suy luận thời gian thực trên ESP32-CAM.")

    if st.session_state["live_running"]:
        time.sleep(0.02)
        st.rerun()


def render_tab_benchmark(client: ESP32DMSClient) -> None:
    st.subheader("📊 A/B Hardware Benchmark (Baseline Int8 vs. Pruned Int8)")
    st.caption(
        "Đánh giá công bằng trên phần cứng thật ESP32-CAM với cùng một tập ảnh kiểm thử 48×48 qua giao thức nhị phân UART."
    )

    source_mode = st.radio(
        "Chọn nguồn ảnh Test",
        options=[
            "Thư mục cục bộ (Awake / Sleepy — MRL Eye Test)",
            "Upload nhiều file ảnh trực tiếp",
            "Chạy nhanh 30 ảnh tổng hợp (Test tốc độ & RAM)",
        ],
        horizontal=True,
    )

    dir_path_str = ""
    max_per_class = 50
    uploaded_files: list[Any] = []

    if source_mode == "Thư mục cục bộ (Awake / Sleepy — MRL Eye Test)":
        c_dir, c_n = st.columns([2.5, 1.0])
        with c_dir:
            dir_path_str = st.text_input(
                "Đường dẫn thư mục chứa 2 thư mục con `Awake` và `Sleepy`",
                placeholder=r"Ví dụ: D:\Datasets\MRL_Eye\test",
            )
        with c_n:
            max_per_class = st.selectbox(
                "Số ảnh mỗi lớp",
                options=[20, 50, 100, 200, 0],
                index=1,
                format_func=lambda n: "Tất cả" if n == 0 else f"{n} ảnh / lớp ({2*n} tổng)",
            )
        if dir_path_str.strip():
            preview_stats = preview_dir_sample_stats(dir_path_str.strip(), int(max_per_class))
            if preview_stats is not None:
                subj_txt = (
                    f"**{preview_stats['n_subjects']} đối tượng (Subjects)** khác nhau"
                    if preview_stats["n_subjects"] > 0
                    else "đa dạng ngẫu nhiên (`seed=42`)"
                )
                st.caption(
                    f"👥 Tập mẫu dự kiến: **{preview_stats['n_selected']} ảnh** "
                    f"(từ {preview_stats['total_available']} ảnh gốc) — {subj_txt}."
                )
    elif source_mode == "Upload nhiều file ảnh trực tiếp":
        uploaded_files = st.file_uploader(
            "Chọn nhiều ảnh (.png, .jpg, .bmp). Hỗ trợ tên chứa `awake`/`sleepy` hoặc chuẩn MRL Eye (`s0001_..._1_...`).",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            accept_multiple_files=True,
        )
    else:
        st.info("Chế độ này tạo 30 ảnh 48×48 tổng hợp cố định (seed=42) để đo Latency, FPS, Flash và Arena RAM.")

    run_btn = st.button(
        "🚀 Chạy A/B Benchmark (Baseline Int8 vs Pruned Int8)",
        type="primary",
        disabled=not client.is_connected or st.session_state["live_running"],
    )

    if run_btn:
        try:
            if source_mode == "Thư mục cục bộ (Awake / Sleepy — MRL Eye Test)":
                if not dir_path_str.strip():
                    st.error("Vui lòng nhập đường dẫn thư mục chứa `Awake` và `Sleepy`.")
                    st.stop()
                samples = load_images_from_dir(Path(dir_path_str.strip()), int(max_per_class))
            elif source_mode == "Upload nhiều file ảnh trực tiếp":
                if not uploaded_files:
                    st.error("Vui lòng upload ít nhất 1 ảnh trước khi chạy benchmark.")
                    st.stop()
                samples = load_images_from_uploads(uploaded_files)
            else:
                samples = generate_synthetic_images(30)

            subjects = {s["subject_id"] for s in samples if s.get("subject_id")}
            n_subjects = len(subjects)
            if n_subjects > 0:
                st.info(
                    f"👥 Số đối tượng (Subjects) trong tập mẫu: **{n_subjects} người** "
                    f"({len(samples)} ảnh, phân tầng ngẫu nhiên `seed=42`)."
                )

            progress_bar = st.progress(0.0)
            status_box = st.empty()

            rows_base, _ = run_model_benchmark(
                client,
                ESP32DMSClient.MODEL_BASELINE,
                "Baseline Int8",
                samples,
                progress_bar,
                status_box,
                0.0,
                0.5,
            )
            rows_pruned, _ = run_model_benchmark(
                client,
                ESP32DMSClient.MODEL_PRUNED,
                "Pruned Int8",
                samples,
                progress_bar,
                status_box,
                0.5,
                0.5,
            )
            st.session_state["selected_model_id"] = ESP32DMSClient.MODEL_PRUNED
            st.session_state["sys_info"] = client.get_system_info(retry=1)

            df_all = pd.DataFrame(rows_base + rows_pruned)
            df_base = df_all[df_all["model_id"] == ESP32DMSClient.MODEL_BASELINE]
            df_pruned = df_all[df_all["model_id"] == ESP32DMSClient.MODEL_PRUNED]

            s_base = summarize_model_metrics(df_base)
            s_prun = summarize_model_metrics(df_pruned)

            compression_ratio = (
                s_base["flash_bytes"] / s_prun["flash_bytes"] if s_prun["flash_bytes"] > 0 else 0.0
            )
            speedup = s_base["mean_ms"] / s_prun["mean_ms"] if s_prun["mean_ms"] > 0 else 0.0

            st.session_state["bench_results"] = {
                "df_all": df_all,
                "s_base": s_base,
                "s_prun": s_prun,
                "compression_ratio": compression_ratio,
                "speedup": speedup,
                "n_subjects": n_subjects,
                "n_samples": len(samples),
            }
            subj_note = f" | {n_subjects} đối tượng (Subjects)" if n_subjects > 0 else ""
            status_box.success(
                f"Hoàn tất A/B Benchmark trên {len(samples)} ảnh{subj_note}! "
                f"Speedup: **{speedup:.2f}×**, Nén Flash: **{compression_ratio:.2f}×**."
            )
        except Exception as exc:
            st.error(f"Lỗi khi chạy Benchmark: {exc}")

    bench = st.session_state.get("bench_results")
    if bench is None:
        return

    df_all: pd.DataFrame = bench["df_all"]
    s_base: dict[str, Any] = bench["s_base"]
    s_prun: dict[str, Any] = bench["s_prun"]
    compression_ratio: float = bench["compression_ratio"]
    speedup: float = bench["speedup"]
    bench_subjects = int(bench.get("n_subjects", 0))
    if bench_subjects > 0:
        st.caption(
            f"📌 Số đối tượng (Subjects) trong tập mẫu: **{bench_subjects} người** "
            f"({bench.get('n_samples', s_base['n_samples'])} ảnh, `seed=42`)."
        )

    flash_reduction_pct = (1.0 - s_prun["flash_bytes"] / max(s_base["flash_bytes"], 1)) * 100.0
    arena_reduction_pct = (1.0 - s_prun["arena_bytes"] / max(s_base["arena_bytes"], 1)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tăng tốc (Speedup)", f"{speedup:.2f}×", f"-{(1 - 1/speedup)*100:.1f}% latency" if speedup > 0 else None)
    k2.metric("Tỷ lệ nén Flash", f"{compression_ratio:.2f}×", f"-{flash_reduction_pct:.1f}% dung lượng")
    k3.metric("Tiết kiệm Arena RAM", f"{s_prun['arena_kb']:.1f} KB ({s_prun['arena_loc']})", f"-{arena_reduction_pct:.1f}% so với Baseline")
    k4.metric("Throughput Pruned", f"{s_prun['fps']:.1f} FPS", f"Baseline: {s_base['fps']:.1f} FPS")

    summary_rows = [
        {
            "Mô hình": "Baseline Int8",
            "Số mẫu Test": s_base["n_samples"],
            "Model Flash (KB)": round(s_base["flash_kb"], 2),
            "Tensor Arena Used (KB)": round(s_base["arena_kb"], 2),
            "Vị trí Arena RAM": s_base["arena_loc"],
            "Latency TB (ms)": round(s_base["mean_ms"], 2),
            "Latency Min (ms)": round(s_base["min_ms"], 2),
            "Latency P95 (ms)": round(s_base["p95_ms"], 2),
            "Latency Max (ms)": round(s_base["max_ms"], 2),
            "Throughput (FPS)": round(s_base["fps"], 2),
            "Hardware Accuracy (%)": round(s_base["acc_pct"], 2) if s_base["has_labels"] else None,
            "Macro F1-Score (%)": round(s_base["f1_pct"], 2) if s_base["has_labels"] else None,
        },
        {
            "Mô hình": "Pruned Int8",
            "Số mẫu Test": s_prun["n_samples"],
            "Model Flash (KB)": round(s_prun["flash_kb"], 2),
            "Tensor Arena Used (KB)": round(s_prun["arena_kb"], 2),
            "Vị trí Arena RAM": s_prun["arena_loc"],
            "Latency TB (ms)": round(s_prun["mean_ms"], 2),
            "Latency Min (ms)": round(s_prun["min_ms"], 2),
            "Latency P95 (ms)": round(s_prun["p95_ms"], 2),
            "Latency Max (ms)": round(s_prun["max_ms"], 2),
            "Throughput (FPS)": round(s_prun["fps"], 2),
            "Hardware Accuracy (%)": round(s_prun["acc_pct"], 2) if s_prun["has_labels"] else None,
            "Macro F1-Score (%)": round(s_prun["f1_pct"], 2) if s_prun["has_labels"] else None,
        },
    ]
    df_summary = pd.DataFrame(summary_rows)

    st.markdown("### 📋 Bảng So Sánh Chuẩn Báo Cáo")
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    st.markdown("### 📈 Biểu đồ So sánh Hiệu năng (300 DPI)")
    fig_bar = create_benchmark_figure(s_base, s_prun, speedup, compression_ratio)
    st.pyplot(fig_bar, use_container_width=True)
    bar_png = fig_to_png_bytes(fig_bar, dpi=300)
    plt.close(fig_bar)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "⬇️ Tải Biểu đồ So sánh (PNG 300 DPI)",
            data=bar_png,
            file_name="esp32cam_ab_benchmark_300dpi.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ Tải Bảng Tổng hợp (CSV)",
            data=df_summary.to_csv(index=False).encode("utf-8-sig"),
            file_name="esp32cam_benchmark_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "⬇️ Tải Dữ liệu Chi tiết từng mẫu (CSV)",
            data=df_all.to_csv(index=False).encode("utf-8-sig"),
            file_name="esp32cam_benchmark_details.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if s_base["has_labels"] and s_prun["has_labels"]:
        st.markdown("### 🎯 Ma trận nhầm lẫn trên Phần cứng thật (Confusion Matrix)")
        fig_cm = create_cm_figure(s_base, s_prun)
        st.pyplot(fig_cm, use_container_width=True)
        cm_png = fig_to_png_bytes(fig_cm, dpi=300)
        plt.close(fig_cm)
        st.download_button(
            "⬇️ Tải Confusion Matrix (PNG 300 DPI)",
            data=cm_png,
            file_name="esp32cam_confusion_matrix_300dpi.png",
            mime="image/png",
        )


def render_tab_diagnostics(client: ESP32DMSClient) -> None:
    st.subheader("🩺 Chẩn đoán & Giám sát Phần cứng ESP32-CAM")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("🔄 Đọc System Info (CMD 0x04)", disabled=not client.is_connected):
            try:
                st.session_state["sys_info"] = client.get_system_info(retry=1)
            except Exception as exc:
                st.error(f"Lỗi đọc System Info: {exc}")
    with c2:
        if st.button("🧹 Xóa Log UART"):
            client.clear_logs()
            st.rerun()

    sys_info = st.session_state.get("sys_info")
    if sys_info:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("CPU Clock", f"{sys_info.get('cpu_mhz', 0)} MHz")
        a2.metric("Camera OV2640", "Sẵn sàng" if sys_info.get("camera_ready") else "Không khả dụng")
        a3.metric("Free Internal SRAM", f"{sys_info.get('free_sram', 0)/1024:.1f} KB")
        a4.metric(
            "Free / Total PSRAM",
            f"{sys_info.get('free_psram', 0)/1024:.1f} KB / {sys_info.get('total_psram', 0)/(1024*1024):.1f} MB",
        )

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Model đang nạp", f"{str(sys_info.get('model', '?')).upper()} (ID {sys_info.get('model_id', '?')})")
        b2.metric("Flash Size", f"{sys_info.get('flash_bytes', 0)/1024:.2f} KB")
        b3.metric(
            "Arena Used / Cap",
            f"{sys_info.get('arena_bytes', 0)/1024:.1f} / {sys_info.get('arena_cap_bytes', 0)/1024:.1f} KB",
        )
        b4.metric("Vị trí Arena", str(sys_info.get("arena_loc", "?")))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Input Type", str(sys_info.get("in_type", "?")))
        c6.metric("Input Scale", f"{float(sys_info.get('in_scale', 0.0)):.8f}")
        c7.metric("Input Zero Point", str(sys_info.get("in_zp", "?")))
        c8.metric("Output Scale / ZP", f"{float(sys_info.get('out_scale', 0.0)):.6f} / {sys_info.get('out_zp', '?')}")

        with st.expander("JSON thô từ ESP32 (CMD 0x04)", expanded=True):
            st.json(sys_info)
    else:
        st.info("Kết nối với ESP32-CAM và nhấn **Đọc System Info** để xem thông số phần cứng.")

    st.markdown("### 📜 Log gói tin `@DMS:` gần nhất")
    logs = client.get_recent_logs()
    if logs:
        st.code("\n".join(logs[-40:]), language="text")
    else:
        st.caption("Chưa có gói tin UART nào được ghi nhận.")


def main() -> None:
    init_session_state()
    client: ESP32DMSClient = st.session_state["client"]

    st.title("👁️ Hệ thống Giám sát Tài xế (DMS) trên ESP32-CAM")
    st.caption(
        "So sánh trực tiếp trên phần cứng thật giữa **Baseline CNN Int8** và **Convex L1 Pruned CNN Int8**."
    )

    render_sidebar(client)

    tab1, tab2, tab3 = st.tabs(
        [
            "1️⃣ Live Demo (Video / Camera / OV2640)",
            "2️⃣ A/B Hardware Benchmark",
            "3️⃣ Chẩn đoán Phần cứng",
        ]
    )

    with tab1:
        render_tab_live(client)
    with tab2:
        render_tab_benchmark(client)
    with tab3:
        render_tab_diagnostics(client)


if __name__ == "__main__":
    main()
