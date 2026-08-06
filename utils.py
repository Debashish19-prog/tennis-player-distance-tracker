import cv2 as cv
import numpy as np

def e_dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def box_mid(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

def get_b(frame, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    tx1 = int(max(0, x1 + w * 0.15))
    tx2 = int(min(frame.shape[1], x2 - w * 0.15))
    ty1 = int(max(0, y1))
    ty2 = int(min(frame.shape[0], y1 + h * 0.80))
    body = frame[ty1:ty2, tx1:tx2]
    if body.size == 0:
        return 0.0
    hsv = cv.cvtColor(body, cv.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2]))