import os
import torch
from torch.utils.data import Dataset
from PIL import Image, UnidentifiedImageError
import pandas as pd


class DrowsyDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        if not os.path.exists(csv_file):
            print(f"CSV {csv_file} không tồn tại. Tạo mới từ thư mục ảnh...")

        self.data = pd.read_csv(csv_file)

        # Chuẩn hóa đường dẫn tuyệt đối
        self.data.iloc[:, 0] = self.data.iloc[:, 0].apply(
            lambda p: os.path.abspath(os.path.normpath(str(p).strip()))
        )

        self.transform = transform

        # Lọc ảnh không tồn tại
        valid_rows = []
        for idx in range(len(self.data)):
            img_path = self.data.iloc[idx, 0]
            label = int(self.data.iloc[idx, 1])
            if os.path.exists(img_path):
                valid_rows.append([img_path, label])
            else:
                print(f" Ảnh không tồn tại, bỏ qua: {img_path}")

        self.data = pd.DataFrame(valid_rows, columns=["path", "label"])
        print(f"Dataset hợp lệ: {len(self.data)} ảnh")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx, 0]
        label = int(self.data.iloc[idx, 1])

        try:
            image = Image.open(img_path).convert("RGB")
            if image.size[0] == 0 or image.size[1] == 0:
                image = Image.new("RGB", (128, 128), (0, 0, 0))
        except (PermissionError, UnidentifiedImageError):
            image = Image.new("RGB", (128, 128), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, label


