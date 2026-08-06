import cv2 as cv
import numpy as np
from config import lower_blue, upper_blue, lower_green, upper_green, dst_pts

kernel = np.ones((5, 5), np.uint8)

def check_validity(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask_court = cv.inRange(hsv, lower_blue,  upper_blue)
    mask_green = cv.inRange(hsv, lower_green, upper_green)
    court_ratio = np.sum(mask_court > 0) / mask_court.size
    green_ratio = np.sum(mask_green > 0) / mask_green.size
    gray_small = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (160, 90))
    variance = np.var(gray_small)
    is_valid = (variance < 2200 and court_ratio <= 0.70 and green_ratio >= 0.30)
    return is_valid, mask_court

def get_homography(mask_court):
    m = cv.morphologyEx(mask_court, cv.MORPH_OPEN,  kernel, iterations=2)
    m = cv.morphologyEx(m,          cv.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv.contourArea)
        peri = cv.arcLength(cnt, True)
        approx = None
        for eps in np.arange(0.01, 0.10, 0.005):
            approx = cv.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                break
        if approx is not None and len(approx) == 4:
            pts = approx.reshape(4, 2)
            s = pts.sum(axis=1); d = np.diff(pts, axis=1)
            tl = pts[np.argmin(s)]; br = pts[np.argmax(s)]
            tr = pts[np.argmin(d)]; bl = pts[np.argmax(d)]
            src_pts = np.array([tl, tr, br, bl], dtype=np.float32)
            sides = [np.linalg.norm(tl - tr), np.linalg.norm(tr - br),
                     np.linalg.norm(br - bl), np.linalg.norm(bl - tl)]
            if min(sides) > 30 and max(sides) / min(sides) < 10:
                new_H, _ = cv.findHomography(src_pts, dst_pts)
                if new_H is not None:
                    return new_H
    return None