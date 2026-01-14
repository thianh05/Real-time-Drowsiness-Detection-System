# **Drowsiness Detection System**

## **Introduction**
Hệ thống phát hiện buồn ngủ theo thời gian thực sử dụng **Computer Vision** và **Deep Learning**.  
Project phân tích khuôn mặt thông qua landmark mắt và miệng (**EAR**, **MAR**) kết hợp mô hình CNN
huấn luyện bằng **PyTorch**. Hệ thống sử dụng **OpenCV** để xử lý webcam thời gian thực,
**dlib** để trích xuất landmark khuôn mặt và hiển thị cảnh báo khi phát hiện trạng thái buồn ngủ.


---

## **Features**
- **Real-time face detection**
- **Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR) analysis**
- **CNN-based drowsiness classification**
- **Visual alert when drowsiness is detected**

---

## **Technologies Used**
- **PyTorch**
- **OpenCV**
- **dlib**
- **SciPy**

---

## **Applications**
- **Driver monitoring system**
- **Fatigue & drowsiness detection**
- **Computer Vision research and learning**

---

## **System Pipeline**
```text
Webcam
  ↓
Face Detection
  ↓
Facial Landmark Extraction
  ↓
EAR / MAR Calculation
  ↓
CNN Model Inference
  ↓
Drowsiness Alert
