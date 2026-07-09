# main.py
import logging
from orchestrator import MultiCameraOrchestrator

logging.basicConfig(level=logging.INFO)

cameras = {
    "cam_01": "rtsp://user:pass@192.168.1.10:554/stream1",
    "cam_02": "rtsp://user:pass@192.168.1.11:554/stream1",
    "cam_03": "rtsp://user:pass@192.168.1.12:554/stream1",
}

orch = MultiCameraOrchestrator(cameras, model_path="yolo11n.pt", device="cuda:0", target_fps=20)
orch.start()

while True:
    result = orch.results_queue.get()  # feed this straight into your L0-L5 pipeline
    print(result["cam_id"], len(result["tracks"]), "active tracks")