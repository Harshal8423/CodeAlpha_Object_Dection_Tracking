import cv2
import time
from detector import ObjectDetector
from tracker import ObjectTracker
import config

def main():

    detector = ObjectDetector(config.MODEL_PATH)
    tracker = ObjectTracker()

    cap = cv2.VideoCapture(config.VIDEO_SOURCE)
    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections, names = detector.detect(frame)
        tracks = tracker.update(detections, frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = map(int, track.to_ltrb())

            cv2.rectangle(frame, (l,t), (r,b), (0,255,0), 2)
            cv2.putText(frame, f"ID:{track_id}",
                        (l, t-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

        # FPS
        curr = time.time()
        fps = 1/(curr-prev_time) if prev_time!=0 else 0
        prev_time = curr
        cv2.putText(frame, f"FPS:{int(fps)}",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,0,255), 2)

        cv2.imshow("Object Detection & Tracking", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()