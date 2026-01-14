import cv2
import numpy as np
import torch
import time
import os
from models import CNN_DrowsinessDetector
from attention_metrics import eye_aspect_ratio, mouth_aspect_ratio

class DrowsinessDetector:
    def __init__(self, predictor_path, model_path="cnn_model.pth", device="cpu"):
        self.device = device

        # Dlib face detector & landmark predictor
        import dlib
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

        # Load CNN model
        self.model = None
        if os.path.exists(model_path):
            print("Loading CNN model...")
            self.model = CNN_DrowsinessDetector(num_classes=2, pretrained=True)
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
        else:
            print(" Không tìm thấy CNN model → dùng rule-based EAR/MAR.")

        # Rule-based thresholds
        self.EYE_AR_THRESH = 0.21
        self.MOUTH_AR_THRESH = 0.6
        self.DROWSY_TIME = 1.5
        self.YAWN_TIME = 1.5
        self.eye_start_time = None
        self.mouth_start_time = None

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)

        rect, leftEye, rightEye, mouth = None, None, None, None
        ear, mar = 0, 0
        label = 0
        drowsy, yawn = False, False

        if len(rects) > 0:
            rect = rects[0]
            shape = self.predictor(gray, rect)
            shape = np.array([[p.x, p.y] for p in shape.parts()])

            leftEye = shape[36:42]
            rightEye = shape[42:48]
            mouth = shape[48:68]

            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
            mar = mouth_aspect_ratio(mouth)

            # --------------------------
            # CNN Predict
            # --------------------------
            if self.model is not None:
                x1, y1 = max(0, rect.left()), max(0, rect.top())
                x2, y2 = min(frame.shape[1], rect.right()), min(frame.shape[0], rect.bottom())
                crop = frame[y1:y2, x1:x2]

                if crop.shape[0] > 0 and crop.shape[1] > 0:
                    crop_tensor = self.model.preprocess(crop)
                    with torch.no_grad():
                        outputs = self.model(crop_tensor)
                        _, predicted = torch.max(outputs, 1)
                        cnn_label = predicted.item()
                        print(f" CNN label: {cnn_label}")

                        if cnn_label == 1:
                            drowsy = True

            # --------------------------
            # Rule-based EAR / MAR
            # --------------------------

            # EAR thấp liên tục → buồn ngủ
            if ear < self.EYE_AR_THRESH:
                if self.eye_start_time is None:
                    self.eye_start_time = time.time()
                elif time.time() - self.eye_start_time >= self.DROWSY_TIME:
                    drowsy = True
            else:
                self.eye_start_time = None

            # MAR cao liên tục → ngáp
            if mar > self.MOUTH_AR_THRESH:
                if self.mouth_start_time is None:
                    self.mouth_start_time = time.time()
                elif time.time() - self.mouth_start_time >= self.YAWN_TIME:
                    yawn = True
            else:
                self.mouth_start_time = None

        # --------------------------------
        # FINAL LABEL: buồn ngủ / ngáp = 1
        # --------------------------------
        if drowsy or yawn:
            label = 1
        else:
            label = 0

        return frame, rect, leftEye, rightEye, mouth, ear, mar, label, drowsy, yawn
