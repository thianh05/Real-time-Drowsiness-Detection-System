import os
import csv

# đường dẫn tới thư mục chứa ảnh
base_path = "archive/train_data"
output_csv = "data.csv"
rows = []

# Quy ước: 1 = buồn ngủ, 0 = tỉnh táo
for label_name in ["drowsy", "notdrowsy"]:
    folder = os.path.join(base_path, label_name)
    label = 1 if label_name == "drowsy" else 0
    
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            file_path = os.path.join(folder, filename)
            rows.append([file_path, label])

# Ghi ra file CSV
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "label"])
    writer.writerows(rows)

print(f"✅ Đã tạo {output_csv} với {len(rows)} ảnh.")
