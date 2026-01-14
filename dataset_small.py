import pandas as pd
import os
from PIL import Image, UnidentifiedImageError
import random

INPUT_CSV = "data.csv"
OUTPUT_CSV = "data_small.csv"
SAMPLE_SIZE = 1500

def is_valid_image(path):
    if not os.path.exists(path):
        return False
    try:
        img = Image.open(path)
        img.verify()
        return True
    except:
        return False

print("Đọc file data.csv...")
df = pd.read_csv(INPUT_CSV)

# Chuẩn hóa path
df.iloc[:, 0] = df.iloc[:, 0].apply(lambda p: os.path.abspath(os.path.normpath(str(p).strip())))

print("Lấy mẫu ngẫu nhiên...")
df_sampled = df.sample(SAMPLE_SIZE, random_state=42)

print("Kiểm tra ảnh hợp lệ...")
clean = []
for i, row in df_sampled.iterrows():
    path, label = row.iloc[0], int(row.iloc[1])
    if is_valid_image(path):
        clean.append([path, label])
    else:
        print(f"Ảnh lỗi bỏ qua: {path}")

clean_df = pd.DataFrame(clean, columns=["path", "label"])
clean_df.to_csv(OUTPUT_CSV, index=False)

print("\nDONE — Dataset nhỏ đã được tạo:", OUTPUT_CSV)
print(" Ảnh hợp lệ:", len(clean_df))
