# camera_reader.py
import cv2
import threading
import time
import logging

logger = logging.getLogger("camera_reader")

class CameraReader:
    """
    Reads an RTSP stream in its own thread and always exposes only
    the most recent frame. This decouples decode rate from inference
    rate — if inference is slower than 20-25fps, we drop frames
    instead of building a backlog (which would add latency).
    """

    def __init__(self, cam_id: str, rtsp_url: str, reconnect_delay: float = 3.0):
        self.cam_id = cam_id
        self.rtsp_url = rtsp_url
        self.reconnect_delay = reconnect_delay

        self._cap = None
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._last_frame_ts = 0.0
        self._running = False
        self._thread = None
        self.frame_count = 0
        self.connected = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"reader-{self.cam_id}")
        self._thread.start()
        return self

    def _open(self):
        # FFMPEG backend with low-latency flags
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep internal buffer minimal
        return cap

    def _run(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._cap = self._open()
                self.connected = self._cap.isOpened()
                if not self.connected:
                    logger.warning(f"[{self.cam_id}] connect failed, retrying in {self.reconnect_delay}s")
                    time.sleep(self.reconnect_delay)
                    continue

            ret, frame = self._cap.read()
            if not ret:
                logger.warning(f"[{self.cam_id}] read failed, reconnecting")
                self._cap.release()
                self._cap = None
                self.connected = False
                time.sleep(self.reconnect_delay)
                continue

            with self._frame_lock:
                self._latest_frame = frame
                self._last_frame_ts = time.time()
                self.frame_count += 1

    def get_latest(self, max_age: float = 1.0):
        """Returns (frame, timestamp) or (None, None) if stale/missing."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None, None
            age = time.time() - self._last_frame_ts
            if age > max_age:
                return None, None  # stream stalled, don't feed stale frames
            return self._latest_frame.copy(), self._last_frame_ts

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()