"""Serial communication client for ESP32-CAM DMS binary-JSON UART protocol."""

from __future__ import annotations

import base64
import binascii
from collections import deque
import json
import struct
import threading
import time
from typing import Any
import weakref

import numpy as np
import serial
from serial.tools import list_ports

_REGISTRY_LOCK = threading.Lock()
_ACTIVE_CLIENTS_BY_PORT: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()


class ESP32ProtocolError(RuntimeError):
    """Raised when ESP32 returns an error payload or malformed response."""


class ESP32DMSClient:
    """Thread-safe UART client for ESP32-CAM DMS firmware (default 460800 baud)."""

    SYNC_BYTE_0 = 0xAA
    SYNC_BYTE_1 = 0x55

    CMD_SWITCH_MODEL = 0x01
    CMD_INFER_IMAGE = 0x02
    CMD_CAPTURE_LIVE = 0x03
    CMD_SYS_INFO = 0x04

    MODEL_BASELINE = 0
    MODEL_PRUNED = 1

    IMG_WIDTH = 48
    IMG_HEIGHT = 48
    IMG_BYTES = IMG_WIDTH * IMG_HEIGHT  # 2304 bytes
    RESP_PREFIX = "@DMS:"
    TX_CHUNK_BYTES = 256
    TX_CHUNK_DELAY_S = 0.002

    def __init__(self, max_logs: int = 120) -> None:
        self._ser: serial.Serial | None = None
        self._lock = threading.Lock()
        self._logs: deque[str] = deque(maxlen=max_logs)

    @staticmethod
    def list_ports() -> list[tuple[str, str]]:
        """Return available serial ports as [(device, description), ...]."""
        ports = list_ports.comports()
        return [(p.device, p.description or p.device) for p in sorted(ports, key=lambda x: x.device)]

    @property
    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    @property
    def port_name(self) -> str:
        return self._ser.port if self._ser is not None else ""

    @property
    def baudrate(self) -> int:
        return int(self._ser.baudrate) if self._ser is not None else 460800

    def connect(self, port: str, baudrate: int = 460800) -> None:
        """Open COM port and wait 2.0s for ESP32-CAM auto-reset boot before flushing RX."""
        port_key = port.strip().upper()
        prev_client: ESP32DMSClient | None = None
        with _REGISTRY_LOCK:
            existing = _ACTIVE_CLIENTS_BY_PORT.get(port_key)
            if existing is not None and existing is not self:
                prev_client = existing
        if prev_client is not None:
            prev_client.disconnect()

        with self._lock:
            self._close_unlocked()
            ser = serial.Serial()
            ser.port = port
            ser.baudrate = baudrate
            ser.bytesize = serial.EIGHTBITS
            ser.parity = serial.PARITY_NONE
            ser.stopbits = serial.STOPBITS_ONE
            ser.timeout = 0.08
            ser.write_timeout = 3.0
            ser.dtr = False
            ser.rts = False
            ser.open()
            try:
                ser.set_buffer_size(rx_size=16384, tx_size=16384)
            except Exception:
                pass
            time.sleep(2.0)
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            self._ser = ser
            with _REGISTRY_LOCK:
                _ACTIVE_CLIENTS_BY_PORT[port_key] = self
            self._append_log(f"[HOST] Connected {port} @ {baudrate} baud")

    def disconnect(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._ser is not None:
            port = self._ser.port
            port_key = str(port or "").strip().upper()
            try:
                if self._ser.is_open:
                    self._ser.close()
            finally:
                self._ser = None
                with _REGISTRY_LOCK:
                    if port_key and _ACTIVE_CLIENTS_BY_PORT.get(port_key) is self:
                        del _ACTIVE_CLIENTS_BY_PORT[port_key]
                self._append_log(f"[HOST] Disconnected {port}")

    def __del__(self) -> None:
        try:
            self.disconnect()
        except Exception:
            pass

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"{ts} | {line}")

    def get_recent_logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    @classmethod
    def build_frame(cls, cmd: int, payload: bytes = b"") -> bytes:
        """Pack [0xAA, 0x55, CMD, LEN_L, LEN_H, PAYLOAD] little-endian frame."""
        if len(payload) > 65535:
            raise ValueError(f"Payload too large: {len(payload)} bytes")
        header = struct.pack("<BBBH", cls.SYNC_BYTE_0, cls.SYNC_BYTE_1, cmd & 0xFF, len(payload))
        return header + payload

    def _write_paced(self, frame: bytes) -> None:
        """Send frame in 256-byte chunks with 2 ms pacing to prevent CH340/ESP32 RX FIFO overflow."""
        assert self._ser is not None
        for offset in range(0, len(frame), self.TX_CHUNK_BYTES):
            chunk = frame[offset : offset + self.TX_CHUNK_BYTES]
            self._ser.write(chunk)
            self._ser.flush()
            if offset + self.TX_CHUNK_BYTES < len(frame):
                time.sleep(self.TX_CHUNK_DELAY_S)

    def _send_and_receive(
        self,
        cmd: int,
        payload: bytes = b"",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        with self._lock:
            if not self.is_connected or self._ser is None:
                raise ConnectionError("Chưa kết nối tới cổng COM của ESP32-CAM.")

            frame = self.build_frame(cmd, payload)
            self._ser.reset_input_buffer()
            self._write_paced(frame)

            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                raw = self._ser.readline()
                if not raw:
                    continue

                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue

                # Log non-image or truncated @DMS lines cleanly
                if len(line) > 320 and '"img_b64"' in line:
                    b64_idx = line.find('"img_b64"')
                    self._append_log(line[:b64_idx] + '"img_b64":"<base64_3072_chars>"}')
                else:
                    self._append_log(line)

                prefix_idx = line.find(self.RESP_PREFIX)
                if prefix_idx == -1:
                    # Ignore stray ESP-IDF/bootloader log lines
                    continue

                json_str = line[prefix_idx + len(self.RESP_PREFIX):].strip()
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    continue

                # Ignore asynchronous boot ready line when waiting for command response
                if data.get("cmd") == 0:
                    continue
                if "cmd" in data and int(data["cmd"]) != cmd:
                    continue

                if not data.get("ok", False):
                    err = data.get("err") or data.get("error") or "unknown_device_error"
                    raise ESP32ProtocolError(f"ESP32 trả về lỗi cho CMD 0x{cmd:02X}: {err}")

                return data

            raise TimeoutError(
                f"Hết thời gian chờ phản hồi @DMS cho lệnh CMD 0x{cmd:02X} ({timeout_s:.1f}s)."
            )

    def switch_model(self, model_id: int) -> dict[str, Any]:
        if model_id not in (self.MODEL_BASELINE, self.MODEL_PRUNED):
            raise ValueError(f"model_id không hợp lệ: {model_id}")
        return self._send_and_receive(self.CMD_SWITCH_MODEL, bytes([model_id]), timeout_s=8.0)

    def infer_image(self, img_48x48_bytes: bytes) -> dict[str, Any]:
        if len(img_48x48_bytes) != self.IMG_BYTES:
            raise ValueError(
                f"Ảnh đầu vào phải có đúng {self.IMG_BYTES} bytes (48x48 uint8), "
                f"nhận được {len(img_48x48_bytes)} bytes."
            )
        return self._send_and_receive(self.CMD_INFER_IMAGE, img_48x48_bytes, timeout_s=15.0)

    def capture_live(self) -> dict[str, Any]:
        return self._send_and_receive(self.CMD_CAPTURE_LIVE, b"", timeout_s=15.0)

    def get_system_info(self, retry: int = 1) -> dict[str, Any]:
        """Query CMD 0x04 with 5.0s timeout and automatic retry on fresh boot."""
        last_exc: Exception | None = None
        attempts = max(1, 1 + retry)
        for attempt in range(attempts):
            try:
                return self._send_and_receive(self.CMD_SYS_INFO, b"", timeout_s=5.0)
            except (TimeoutError, ESP32ProtocolError) as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(0.35)
        assert last_exc is not None
        raise last_exc

    def get_sys_info(self, retry: int = 1) -> dict[str, Any]:
        """Backward-compatible alias for get_system_info()."""
        return self.get_system_info(retry=retry)

    @classmethod
    def decode_img_b64(cls, img_b64: str) -> np.ndarray:
        try:
            raw = base64.b64decode(img_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Base64 decode error: {exc}") from exc
        if len(raw) != cls.IMG_BYTES:
            raise ValueError(f"Decoded image size {len(raw)} != {cls.IMG_BYTES}")
        return np.frombuffer(raw, dtype=np.uint8).reshape((cls.IMG_HEIGHT, cls.IMG_WIDTH))
