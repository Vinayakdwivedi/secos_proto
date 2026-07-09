# tracker_manager.py
from deep_sort_realtime.deepsort_tracker import DeepSort

class TrackerManager:
    """Keeps one DeepSort instance per camera -- track IDs must never
    leak across cameras."""

    def __init__(self, max_age=30, n_init=3, max_cosine_distance=0.3):
        self._trackers = {}
        self.max_age = max_age
        self.n_init = n_init
        self.max_cosine_distance = max_cosine_distance

    def _get(self, cam_id):
        if cam_id not in self._trackers:
            self._trackers[cam_id] = DeepSort(
                max_age=self.max_age,
                n_init=self.n_init,
                max_cosine_distance=self.max_cosine_distance,
                nn_budget=100,
                embedder="mobilenet",   # lightweight embedder, good for CPU-bound reID
                embedder_gpu=True,
                half=True,
            )
        return self._trackers[cam_id]

    def update(self, cam_id, detections, frame):
        """
        detections: list of (x1,y1,x2,y2,conf,cls)
        Returns list of confirmed tracks: (track_id, x1,y1,x2,y2, cls)
        """
        ds_input = []
        for x1, y1, x2, y2, conf, cls in detections:
            w, h = x2 - x1, y2 - y1
            ds_input.append(([x1, y1, w, h], conf, cls))

        tracks = self._get(cam_id).update_tracks(ds_input, frame=frame)

        results = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            l, top, r, b = t.to_ltrb()
            results.append((t.track_id, l, top, r, b, t.get_det_class()))
        return results

    def remove_camera(self, cam_id):
        self._trackers.pop(cam_id, None)