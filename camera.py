import time

import av
import cv2
from streamlit_webrtc import VideoProcessorBase

from detection.face_detection import FaceDetector
from detection.feature_extraction import LEFT_EYE, MOUTH, RIGHT_EYE, FeatureTracker, ear_mar
from utils import history
from utils.preprocessing import to_model_input


class FatigueProcessor(VideoProcessorBase):
    """Memproses video yang dikirim browser pengguna."""

    def __init__(self, model, features, threshold, calibrate, session):
        self.model, self.features, self.session = model, features, session
        self.detector = FaceDetector()
        self.tracker = FeatureTracker(threshold, calibrate)
        self.result = ("Menunggu wajah...", None, None)  # pesan, fitur, label
        self.last_ms, self.last_save, self.last_label = 0, 0.0, None
        self.last_face = time.monotonic()

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        now = time.monotonic()
        self.last_ms = max(int(now * 1000), self.last_ms + 1)
        points = self.detector.detect(img, self.last_ms)
        if points is None:
            if now - self.last_face > 2:
                self.tracker.reset()
            self.result = ("Wajah tidak terdeteksi.", None, None)
        else:
            self.last_face = now
            for i in RIGHT_EYE + LEFT_EYE + MOUTH:
                cv2.circle(img, tuple(map(int, points[i])), 2, (0, 255, 0), -1)
            self.process(points, now)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def process(self, points, now):
        v = self.tracker.update(*ear_mar(points), now)
        if v is None:
            self.result = ("Kalibrasi: buka mata dan tatap kamera...", None, None)
            return
        label = None
        if v["ready"]:
            label = self.model.predict(to_model_input(v, self.features))[0]
            if self.session and (label != self.last_label or now - self.last_save >= 5):
                history.save(v, label, self.session)
                self.last_save, self.last_label = now, label
        self.result = ("Mengumpulkan data (30 detik)...", v, label)
