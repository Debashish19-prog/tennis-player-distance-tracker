import cv2 as cv
import numpy as np
from ultralytics import YOLO
from config import min_x, max_x, min_y, max_y, MODEL_PATH
from utils import get_b

model = YOLO(MODEL_PATH)

def good_players(frame, h_m):
    res = model(frame, verbose=False, classes=[0], conf=0.15, imgsz=960)
    out = []
    for box in res[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if get_b(frame, [x1, y1, x2, y2]) < 100.0:
            continue
        feet_x = int((x1 + x2) / 2)
        feet_y = y2 + int((y2 - y1) * 0.05)
        pt = np.array([[feet_x, feet_y]], dtype=np.float32).reshape(-1, 1, 2)
        wp = cv.perspectiveTransform(pt, h_m)[0][0]
        wx, wy = float(wp[0]), float(wp[1])
        
        if min_x <= wx <= max_x and min_y <= wy <= max_y:
            out.append({'box': [x1, y1, x2, y2], 'warped': (wx, wy),
                        'conf': float(box.conf[0])})
    return out