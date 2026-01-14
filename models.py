# models.py
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import cv2

class CNN_DrowsinessDetector(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, device="cpu"):
        super(CNN_DrowsinessDetector, self).__init__()

        self.device = device

        # Backbone ResNet18
        if pretrained:
            self.base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            self.base = models.resnet18(weights=None)

        # Thay lớp fully connected cuối cùng
        self.base.fc = nn.Linear(self.base.fc.in_features, num_classes)

        # Transform chuẩn ResNet18
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def forward(self, x):
        return self.base(x)

    def preprocess(self, img):
        """
        Chuẩn hóa ảnh cho model:
        - img: numpy BGR (OpenCV)
        - output: torch.Tensor [1, 3, 224, 224] trên device
        """
        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # numpy -> PIL
        img = Image.fromarray(img)

        # Transform + batch dimension
        img = self.transform(img).unsqueeze(0).to(self.device)

        return img
