import cv2
import time
from face_detection import DrowsinessDetector
from ui_alerts import render

# Khởi tạo model
detector = DrowsinessDetector(
    predictor_path="shape_predictor_68_face_landmarks.dat",
    model_path="cnn_model.pth",
    device="cpu"
)

# PERCLOS
TOTAL_FRAMES = 0
CLOSED_FRAMES = 0
EAR_THRESH = 0.21  # đồng bộ với DrowsinessDetector

# Reset PERCLOS mỗi 60 giây
PERCLOS_RESET_TIME = 60
start_time = time.time()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print(" Không mở được camera!")
    exit()

print("Phát hiện buồn ngủ... (nhấn ESC để thoát)")

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Không đọc được frame!")
        break

    # Xử lý frame
    frame, face, le, re, mo, ear, mar, label, drowsy, yawn = detector.process_frame(frame)

    # --- Tính PERCLOS chỉ khi mắt được phát hiện ---
    if le is not None and re is not None:
        TOTAL_FRAMES += 1
        if ear < EAR_THRESH:
            CLOSED_FRAMES += 1

    perclos = CLOSED_FRAMES / max(1, float(TOTAL_FRAMES))

    # Reset PERCLOS mỗi 60 giây
    if time.time() - start_time > PERCLOS_RESET_TIME:
        TOTAL_FRAMES = 0
        CLOSED_FRAMES = 0
        start_time = time.time()

    # Hiển thị UI
    frame = render(frame, face, le, re, mo, ear, mar, label, drowsy, yawn, perclos)

    cv2.imshow("Drowsiness Detection", frame)

    # Thoát bằng ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
