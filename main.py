import cv2 as cv
import numpy as np

from config import VIDEO_PATH
from court import check_validity, get_homography
from detector import good_players
from tracker import tracker_upd, match

cap = cv.VideoCapture(VIDEO_PATH)
frame_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)
if fps <= 0 or np.isnan(fps):
    fps = 25.0

cv.namedWindow('Tennis Tracking', cv.WINDOW_NORMAL)
cv.resizeWindow('Tennis Tracking', frame_w, frame_h)
print("Processing... Press 'q' or ESC to quit.")

h_m = None
trackers = []
next_id = 0
players = {"Sharapova": 0.0, "Wozniacki": 0.0}

frame_count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Done!")
        break
    frame_count += 1

    frame_valid, mask_court = check_validity(frame)

    if frame_valid:
        new_H = get_homography(mask_court)
        if new_H is not None:
            if h_m is not None and np.all(np.isfinite(new_H - h_m)):
                if np.linalg.norm(new_H - h_m) > 50.0:
                    trackers = [t for t in trackers if t.miss == 0]
            h_m = new_H

        if h_m is not None:
            candidates = good_players(frame, h_m)
            trackers = [t for t in trackers if t.is_good()]
            
            if len(trackers) < 2:
                next_id = tracker_upd(trackers, next_id, frame, candidates, players)
                
            if len(trackers) >= 1:
                match(trackers, frame, candidates)

            active = [t for t in trackers if t.miss == 0]
            if len(active) == 2 and active[0].b_cnt > 10 and active[1].b_cnt > 10:
                t_hi, t_lo = (active[0], active[1]) if active[0].avg_b > active[1].avg_b else (active[1], active[0])
                if t_hi.label != "Wozniacki":
                    t_hi.label, t_lo.label = "Wozniacki", "Sharapova"
                    t_hi.dist, t_lo.dist = t_lo.dist, t_hi.dist
                players["Wozniacki"] = t_hi.avg_b
                players["Sharapova"] = t_lo.avg_b
    else:
        for t in trackers:
            t.dist = 0.0
            t.incr()
        trackers = [t for t in trackers if t.is_good()]

    y_offset = 40
    for t in trackers:
        x1, y1, x2, y2 = t.box
        color = (0, 255, 255) if t.label == "Sharapova" else (255, 255, 0)
        cv.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv.putText(frame, t.label, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv.putText(frame, f"{t.label}: {t.dist:.1f}m", (20, y_offset), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        y_offset += 40

    cv.imshow('Tennis Tracking', frame)
    key = cv.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        print("Exiting early.")
        break
    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
cv.destroyAllWindows()