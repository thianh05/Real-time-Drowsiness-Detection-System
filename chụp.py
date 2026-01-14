import cv2
import os

# Tạo 2 thư mục lưu ảnh
os.makedirs("dataset/drowsy", exist_ok=True)
os.makedirs("dataset/notdrowsy", exist_ok=True)

# Mở webcam
cap = cv2.VideoCapture(0)

# Đếm số ảnh đã có
count_d = len(os.listdir("dataset/drowsy"))
count_n = len(os.listdir("dataset/notdrowsy"))

print("====================================")
print("  HƯỚNG DẪN CHỤP ẢNH DATASET")
print("------------------------------------")
print("  Nhấn D  → chụp ảnh BUỒN NGỦ")
print("  Nhấn N  → chụp ảnh TỈNH TÁO")
print("  Nhấn Q  → thoát")
print("====================================")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Hiển thị lên màn hình
    cv2.putText(frame, "Press D = Drowsy | N = Not Drowsy | Q = Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Capture Images", frame)

    key = cv2.waitKey(1) & 0xFF

    # Thoát
    if key == ord('q'):
        break

    # Chụp ảnh BUỒN NGỦ
    if key == ord('d'):
        count_d += 1
        filename = f"drowsy_{count_d:04d}.jpg"
        cv2.imwrite(os.path.join("dataset/drowsy", filename), frame)
        print(f"📸 Saved {filename}")

    # Chụp ảnh TỈNH TÁO
    if key == ord('n'):
        count_n += 1
        filename = f"notdrowsy_{count_n:04d}.jpg"
        cv2.imwrite(os.path.join("dataset/notdrowsy", filename), frame)
        print(f"📸 Saved {filename}")

cap.release()
cv2.destroyAllWindows()
