from deep_sort_realtime.deepsort_tracker import DeepSort

class ObjectTracker:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)

    def update(self, detections, frame):
        dets = []

        for d in detections:
            x1, y1, x2, y2, conf, cls = d

            w = x2 - x1
            h = y2 - y1

            # DeepSORT format
            dets.append(([x1, y1, w, h], conf, str(cls)))

        tracks = self.tracker.update_tracks(dets, frame=frame)
        return tracks