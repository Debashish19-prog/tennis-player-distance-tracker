import numpy as np
from config import PPM, ASSOC_THRESH, MAX_MISSING, net_y
from utils import e_dist, box_mid, get_b

class Track:
    def __init__(self, _id, box, warped, conf, label):
        self.id     = _id
        self.box    = box
        self.warped = warped
        self.conf   = conf
        self.label  = label
        self.miss   = 0
        self.hits   = 1

        self.total_b = 0.0
        self.b_cnt = 0
        self.avg_b = 0.0

        self.sz = 30
        self.p_x = [warped[0]] * self.sz
        self.p_y = [warped[1]] * self.sz
        self.p_med = warped
        self.dist = 0.0

    def update(self, frame, box, warped, conf):
        was_missing = self.miss > 0
        
        a = 0.0 if was_missing else 0.6
        self.box = [int(a * self.box[i] + (1 - a) * box[i]) for i in range(4)]
        self.warped = (a * self.warped[0] + (1 - a) * warped[0],
                       a * self.warped[1] + (1 - a) * warped[1])
        self.conf   = conf
        self.miss = 0
        self.hits += 1

        if not was_missing:
            self.p_x.append(warped[0])
            self.p_y.append(warped[1])
            if len(self.p_x) > self.sz:
                self.p_x.pop(0)
                self.p_y.pop(0)

            cur_med = (float(np.median(self.p_x)), float(np.median(self.p_y)))
            step_m = e_dist(self.p_med, cur_med) / PPM
            if 0.35 < step_m < 4.0:
                self.dist += step_m
                self.p_med = cur_med
        else:
            self.p_x = [warped[0]] * self.sz
            self.p_y = [warped[1]] * self.sz
            self.p_med = warped

        b = get_b(frame, self.box)
        self.total_b += b
        self.b_cnt += 1
        self.avg_b = self.total_b / self.b_cnt

    def incr(self):
        self.miss += 1

    def is_good(self, max_missing=MAX_MISSING):
        return self.miss <= max_missing


def tracker_n(trackers, next_id, frame, cand, label):
    t = Track(next_id, cand['box'], cand['warped'], cand['conf'], label)
    b = get_b(frame, cand['box'])
    t.total_b = b
    t.b_cnt = 1
    t.avg_b = b
    trackers.append(t)
    return next_id + 1, t

def tracker_upd(trackers, next_id, frame, candidates, players):
    upper = sorted([c for c in candidates if c['warped'][1] <  net_y],
                   key=lambda c: c['conf'], reverse=True)
    lower = sorted([c for c in candidates if c['warped'][1] >= net_y],
                   key=lambda c: c['conf'], reverse=True)

    have_upper = any(t.warped[1] <  net_y and t.miss == 0 for t in trackers)
    have_lower = any(t.warped[1] >= net_y and t.miss == 0 for t in trackers)

    if not have_upper and not have_lower and upper and lower:
        u_b = get_b(frame, upper[0]['box'])
        l_b = get_b(frame, lower[0]['box'])
        if players["Wozniacki"] > 0 and players["Sharapova"] > 0:
            sha, woz = players["Sharapova"], players["Wozniacki"]
            normal  = abs(u_b - sha) + abs(l_b - woz)
            swapped = abs(u_b - woz) + abs(l_b - sha)
            if normal <= swapped:
                next_id, _ = tracker_n(trackers, next_id, frame, upper[0], "Sharapova")
                next_id, _ = tracker_n(trackers, next_id, frame, lower[0], "Wozniacki")
            else:
                next_id, _ = tracker_n(trackers, next_id, frame, upper[0], "Wozniacki")
                next_id, _ = tracker_n(trackers, next_id, frame, lower[0], "Sharapova")
        else:
            if l_b > u_b:
                next_id, _ = tracker_n(trackers, next_id, frame, upper[0], "Sharapova")
                next_id, _ = tracker_n(trackers, next_id, frame, lower[0], "Wozniacki")
            else:
                next_id, _ = tracker_n(trackers, next_id, frame, upper[0], "Wozniacki")
                next_id, _ = tracker_n(trackers, next_id, frame, lower[0], "Sharapova")
        return next_id

    if not have_upper and upper:
        lower_alive = [t for t in trackers if t.warped[1] >= net_y and t.miss == 0]
        other = "Sharapova" if (lower_alive and lower_alive[0].label == "Wozniacki") else "Wozniacki"
        next_id, _ = tracker_n(trackers, next_id, frame, upper[0], other)
        
    if not have_lower and lower:
        upper_alive = [t for t in trackers if t.warped[1] < net_y and t.miss == 0]
        other = "Wozniacki" if (upper_alive and upper_alive[0].label == "Sharapova") else "Sharapova"
        next_id, _ = tracker_n(trackers, next_id, frame, lower[0], other)
        
    return next_id

def match(trackers, frame, candidates):
    used = set()
    for t in trackers:
        best_idx, best_cost = None, float('inf')
        prev_c = box_mid(t.box)
        prev_h = t.box[3] - t.box[1]
        for i, c in enumerate(candidates):
            if i in used:
                continue
            d = e_dist(prev_c, box_mid(c['box']))
            cand_h = c['box'][3] - c['box'][1]
            cost = d + 0.5 * abs(prev_h - cand_h) / max(prev_h, 1) * 50
            if cost < best_cost:
                best_cost, best_idx = cost, i
        if best_idx is not None and best_cost < ASSOC_THRESH:
            t.update(frame,
                     candidates[best_idx]['box'],
                     candidates[best_idx]['warped'],
                     candidates[best_idx]['conf'])
            used.add(best_idx)
        else:
            t.incr()