import numpy as np

PPM = 50
COURT_W_M, COURT_L_M = 10.97, 23.77
dst_w = int(COURT_W_M * PPM)
dst_h = int(COURT_L_M * PPM)
dst_pts = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]])

margin = int(1.0 * PPM)
min_x, max_x = -margin, dst_w + margin
min_y, max_y = -int(7.0 * PPM), dst_h + int(7.0 * PPM)

net_y = dst_h / 2

ASSOC_THRESH = 150
MAX_MISSING = 15

lower_blue  = np.array([90, 40, 40])
upper_blue  = np.array([130, 255, 255])
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

VIDEO_PATH = 'tennis_video_assignment.mp4'
MODEL_PATH = 'yolov8n.pt'