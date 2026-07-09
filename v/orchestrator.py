# orchestrator.py
import time
import logging
import threading
from queue import Queue, Full

from camera_reader import CameraReader
from batch_detector import BatchDetector
from tracker_manager import TrackerManager

logger = logging.getLogger("orchestrator")

class MultiCameraOrchestrator:
    def __init__(self, camera_configs: dict, model_path="yolo11n.pt",
                 device="cuda:0", target_fps=20, person_only=True):
        """
        camera_configs: {cam_id: rtsp_url}
        target_fps: the *inference* loop rate. Each camera's source can be
                    20-25fps; we don't need to run the detector faster than
                    that since we always grab the freshest frame anyway.
        """
        self.readers = {
            cam_id: CameraReader(cam_id, url).start()
            for cam_id, url in camera_configs.items()
        }
        self.detector = BatchDetector(
            model_path=model_path,
            device=device,
            classes=[0] if person_only else None,  # 'person' class only-> less compute, more throughput
        )
        self.tracker_mgr = TrackerManager()
        self.target_dt = 1.0 / target_fps
        self._running = False
        self.results_queue = Queue(maxsize=200)  # feeds your L0-L5 pipeline

    def _loop(self):
        while self._running:
            loop_start = time.time()

            cam_ids, frames = [], []
            for cam_id, reader in self.readers.items():
                frame, ts = reader.get_latest(max_age=1.0)
                if frame is not None:
                    cam_ids.append(cam_id)
                    frames.append(frame)

            if not frames:
                time.sleep(0.01)
                continue

            # single batched GPU forward pass for all live cameras
            det_by_cam = self.detector.infer_batch(cam_ids, frames)

            for cam_id, frame in zip(cam_ids, frames):
                dets = det_by_cam.get(cam_id, [])
                tracks = self.tracker_mgr.update(cam_id, dets, frame)

                payload = {
                    "cam_id": cam_id,
                    "timestamp": time.time(),
                    "tracks": tracks,   # (track_id, x1,y1,x2,y2, cls)
                }
                try:
                    self.results_queue.put_nowait(payload)
                except Full:
                    # downstream (your L0-L5 escalation) is falling behind;
                    # drop oldest rather than blocking the inference loop
                    try:
                        self.results_queue.get_nowait()
                    except Exception:
                        pass
                    self.results_queue.put_nowait(payload)

            elapsed = time.time() - loop_start
            sleep_for = self.target_dt - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                logger.warning(
                    "Inference loop over budget: %.1fms for %d cams (target %.1fms)",
                    elapsed * 1000, len(cam_ids), self.target_dt * 1000
                )

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Orchestrator started for %d cameras", len(self.readers))

    def stop(self):
        self._running = False
        self._thread.join(timeout=3)
        for r in self.readers.values():
            r.stop()

    def add_camera(self, cam_id, rtsp_url):
        self.readers[cam_id] = CameraReader(cam_id, rtsp_url).start()

    def remove_camera(self, cam_id):
        if cam_id in self.readers:
            self.readers[cam_id].stop()
            del self.readers[cam_id]
        self.tracker_mgr.remove_camera(cam_id)