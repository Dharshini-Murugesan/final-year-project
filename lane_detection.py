"""
lane_detection.py
Lane Line Detection + Lane Departure Warning using OpenCV.
Alerts driver when vehicle drifts out of lane.
"""

import cv2
import numpy as np
import time
import threading


class LaneDetector:
    def __init__(self):
        self.left_fit_avg     = None
        self.right_fit_avg    = None
        self.smoothing        = 0.8
        self.lane_center      = None
        self.frame_center     = None
        self.departure_status = "Lane OK"
        self.departure_alarm  = False
        self._alarm_thread    = None
        self.WARNING_OFFSET   = 60
        self.DANGER_OFFSET    = 120
        self.last_alarm_time  = 0
        self.ALARM_COOLDOWN   = 3

    def process(self, frame):
        height, width     = frame.shape[:2]
        self.frame_center = width // 2
        roi   = self._region_of_interest(frame, height, width)
        edges = self._canny_edges(roi)
        lines = self._hough_lines(edges)
        lane_frame = frame.copy()
        if lines is not None:
            left_line, right_line = self._average_slope_intercept(lines, height, width)
            self._smooth_lines(left_line, right_line)
            self._draw_lanes(lane_frame, height, width)
            self._check_lane_departure(lane_frame, height, width)
            status = self.departure_status
        else:
            self.departure_status = "No Lane"
            status = "No Lane"
        return lane_frame, status

    def _check_lane_departure(self, frame, height, width):
        y_ref   = int(height * 0.85)
        left_x  = None
        right_x = None
        if self.left_fit_avg is not None:
            s, b = self.left_fit_avg
            try:
                left_x = int((y_ref - b) / s)
            except Exception:
                pass
        if self.right_fit_avg is not None:
            s, b = self.right_fit_avg
            try:
                right_x = int((y_ref - b) / s)
            except Exception:
                pass
        if left_x is not None and right_x is not None:
            self.lane_center = (left_x + right_x) // 2
        elif left_x is not None:
            self.lane_center = left_x + 160
        elif right_x is not None:
            self.lane_center = right_x - 160
        else:
            self.lane_center = self.frame_center

        offset = self.lane_center - self.frame_center

        cv2.circle(frame, (self.frame_center, y_ref), 6, (255, 255, 255), -1)
        cv2.circle(frame, (self.lane_center,  y_ref), 6, (0, 255, 255),   -1)
        cv2.line(frame, (self.frame_center, y_ref), (self.lane_center, y_ref), (0, 255, 255), 2)

        direction = "RIGHT" if offset > 0 else "LEFT"
        cv2.putText(frame, f"Offset: {abs(offset)}px {direction}",
                    (10, height - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        abs_offset = abs(offset)
        if abs_offset > self.DANGER_OFFSET:
            side = "RIGHT" if offset > 0 else "LEFT"
            self.departure_status = f"LANE DEPARTURE {side}!"
            self._draw_departure_warning(frame, height, width, "danger", side)
            self._trigger_lane_alarm()
        elif abs_offset > self.WARNING_OFFSET:
            side = "RIGHT" if offset > 0 else "LEFT"
            self.departure_status = f"Drifting {side}"
            self._draw_departure_warning(frame, height, width, "warning", side)
        else:
            self.departure_status = "Lane OK"

    def _draw_departure_warning(self, frame, height, width, level, side):
        if level == "danger":
            message = f"LANE DEPARTURE  STEER {side}!"
            t = int(time.time() * 4) % 2
            if t == 0:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 5)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 40), (width, 82), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, message, (width // 2 - 220, 70),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
        elif level == "warning":
            message = f"Drifting {side}  Correct steering"
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 40), (width, 78), (0, 100, 180), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(frame, message, (width // 2 - 190, 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    def _trigger_lane_alarm(self):
        now = time.time()
        if now - self.last_alarm_time < self.ALARM_COOLDOWN:
            return
        self.last_alarm_time = now
        if not self.departure_alarm:
            self.departure_alarm = True
            self._alarm_thread = threading.Thread(target=self._play_lane_alarm, daemon=True)
            self._alarm_thread.start()

    def _play_lane_alarm(self):
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1500, 200)
                time.sleep(0.1)
        except ImportError:
            for _ in range(3):
                print("\a", end="", flush=True)
                time.sleep(0.2)
        self.departure_alarm = False

    def _canny_edges(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.Canny(blur, 50, 150)

    def _region_of_interest(self, frame, height, width):
        mask    = np.zeros_like(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        polygon = np.array([[
            (int(width * 0.05), height),
            (int(width * 0.45), int(height * 0.55)),
            (int(width * 0.55), int(height * 0.55)),
            (int(width * 0.95), height),
        ]], dtype=np.int32)
        cv2.fillPoly(mask, polygon, 255)
        masked = frame.copy()
        for c in range(3):
            masked[:, :, c] = cv2.bitwise_and(frame[:, :, c], mask)
        return masked

    def _hough_lines(self, edges):
        return cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=40, maxLineGap=150)

    def _average_slope_intercept(self, lines, height, width):
        left_lines, right_lines = [], []
        mid_x = width / 2
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            slope     = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            if abs(slope) < 0.3:
                continue
            if slope < 0 and x1 < mid_x and x2 < mid_x:
                left_lines.append((slope, intercept))
            elif slope > 0 and x1 > mid_x and x2 > mid_x:
                right_lines.append((slope, intercept))
        left_avg  = np.mean(left_lines,  axis=0) if left_lines  else None
        right_avg = np.mean(right_lines, axis=0) if right_lines else None
        return left_avg, right_avg

    def _smooth_lines(self, left, right):
        alpha = self.smoothing
        if left is not None:
            self.left_fit_avg = (
                left if self.left_fit_avg is None
                else alpha * np.array(self.left_fit_avg) + (1 - alpha) * np.array(left)
            )
        if right is not None:
            self.right_fit_avg = (
                right if self.right_fit_avg is None
                else alpha * np.array(self.right_fit_avg) + (1 - alpha) * np.array(right)
            )

    def _slope_intercept_to_coords(self, slope, intercept, y_start, y_end):
        x_start = int((y_start - intercept) / slope)
        x_end   = int((y_end   - intercept) / slope)
        return (x_start, int(y_start)), (x_end, int(y_end))

    def _draw_lanes(self, frame, height, width):
        y_bottom = height
        y_top    = int(height * 0.58)
        overlay  = frame.copy()
        pts_left = pts_right = None
        if self.left_fit_avg is not None:
            s, b = self.left_fit_avg
            try:
                p1, p2   = self._slope_intercept_to_coords(s, b, y_bottom, y_top)
                cv2.line(frame, p1, p2, (0, 255, 0), 4)
                pts_left = [p1, p2]
            except (ZeroDivisionError, OverflowError):
                pass
        if self.right_fit_avg is not None:
            s, b = self.right_fit_avg
            try:
                p1, p2    = self._slope_intercept_to_coords(s, b, y_bottom, y_top)
                cv2.line(frame, p1, p2, (0, 255, 0), 4)
                pts_right = [p1, p2]
            except (ZeroDivisionError, OverflowError):
                pass
        if pts_left and pts_right:
            poly_pts = np.array([
                pts_left[0], pts_left[1],
                pts_right[1], pts_right[0]
            ], dtype=np.int32)
            cv2.fillPoly(overlay, [poly_pts], (0, 200, 100))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)