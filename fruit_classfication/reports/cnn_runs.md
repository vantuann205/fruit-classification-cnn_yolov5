# Thực nghiệm CNN phân loại trái cây

Dùng split cố định trong `data/` (3,505 train, 750 validation, 755 test). Ánh xạ lớp `Buoi=0`, `Hong=1`, `dudu=2`.
SHA-256 của `split_manifest.csv` với xuống dòng LF `a73261b0f09e99e99d0b305643491262c421e72a6b115c01e8aafce26d835754`.

Mọi lần chạy khởi tạo backbone từ ImageNet, seed 42, ảnh RGB resize bilinear 224 × 224, Adam, categorical cross-entropy và dropout 0,2. Tập train dùng lật ngang, xoay ±25°, zoom 0–20%, chỉnh sáng ±25% và tương phản ±20%.
Head được huấn luyện 2 epoch với LR `1e-3`. Khi fine-tune, chỉ phần cuối backbone được mở băng và các lớp BatchNormalization giữ nguyên trọng số lẫn thống kê.

## Hyperparameter và kết quả validation

| Run | Backbone | Batch | LR head | LR fine-tune | Epoch head + fine-tune | Số lớp cuối xét mở băng | Số lớp backbone có trọng số được cập nhật | Epoch tốt nhất | Val accuracy | Val loss | Thời gian (s) | Thiết bị / dtype |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M00 | MobileNetV2 | 32 | 1e-3 | — | 2 + 0 | 0 | 0 | 2 | 87.20% | 0.3143 | 207.2 | CPU / `float32` |
| M01 | MobileNetV2 | 32 | 1e-3 | 1e-05 | 2 + 3 | 20 | 7 | 5 | 91.07% | 0.2169 | 123.7 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |
| M02 | MobileNetV2 | 32 | 1e-3 | 3e-05 | 2 + 3 | 20 | 7 | 4 | 92.13% | 0.2002 | 105.3 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |
| M03 | MobileNetV2 | 16 | 1e-3 | 3e-05 | 2 + 3 | 20 | 7 | 5 | 93.60% | 0.1769 | 156.4 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |
| M04 | MobileNetV2 | 32 | 1e-3 | 3e-05 | 2 + 3 | 40 | 13 | 5 | 93.07% | 0.1788 | 124.3 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |
| M05 | MobileNetV2 | 32 | 1e-3 | 3e-05 | 2 + 5 | 40 | 13 | 7 | 93.07% | 0.1642 | 162.3 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |
| R01 | ResNet50 | 16 | 1e-3 | 3e-05 | 2 + 3 | 32 | 10 | 5 | 94.40% | 0.1674 | 239.5 | NVIDIA GeForce RTX 3050 6GB Laptop GPU / `mixed_float16` |

M00 là mốc so sánh với backbone đóng băng. Với mỗi run fine-tune, chọn epoch trong giai đoạn fine-tune có validation accuracy cao nhất, ưu tiên validation loss thấp hơn khi hòa. Dùng cùng tiêu chí giữa các run fine-tune để chọn mô hình bàn giao.

## Mô hình bàn giao và kết quả test

- Run được chọn **R01 (ResNet50)** ở epoch 5 với validation accuracy **94.40%**.
- Validation accuracy sau khi nạp lại mô hình float32 **94.40%**.
- Đánh giá file [`cnn_best.keras`](../models/cnn_best.keras) đã nạp lại trên toàn bộ tập test. Accuracy **94.70%** (715/755), loss **0.1573**.
- SHA-256 của mô hình `b4b16b44e5b0be495c615a1e321816d4ac3307961fc889f01ecbaba542feaf38`.

| Nhãn thật \ Dự đoán | Buoi | Hong | dudu |
|---|---:|---:|---:|
| Buoi | 210 | 10 | 4 |
| Hong | 4 | 247 | 2 |
| dudu | 14 | 6 | 258 |

## Nhật ký theo epoch

### M00

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 73.78% | 0.6366 | 84.53% | 0.3715 |
| 2 | Head | 86.31% | 0.3719 | 87.20% | 0.3143 |

### M01

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 74.72% | 0.6283 | 84.67% | 0.3823 |
| 2 | Head | 86.70% | 0.3701 | 88.27% | 0.3037 |
| 3 | Fine-tune | 88.45% | 0.2993 | 90.27% | 0.2412 |
| 4 | Fine-tune | 90.36% | 0.2622 | 90.80% | 0.2299 |
| 5 | Fine-tune | 91.81% | 0.2309 | 91.07% | 0.2169 |

### M02

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 74.18% | 0.6249 | 85.47% | 0.3794 |
| 2 | Head | 87.13% | 0.3550 | 88.93% | 0.2978 |
| 3 | Fine-tune | 88.84% | 0.3003 | 90.40% | 0.2205 |
| 4 | Fine-tune | 91.95% | 0.2186 | 92.13% | 0.2002 |
| 5 | Fine-tune | 93.21% | 0.1850 | 90.00% | 0.2403 |

### M03

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 78.43% | 0.5328 | 88.27% | 0.3019 |
| 2 | Head | 87.90% | 0.3259 | 89.47% | 0.2842 |
| 3 | Fine-tune | 89.87% | 0.2692 | 91.07% | 0.2325 |
| 4 | Fine-tune | 92.70% | 0.1941 | 93.60% | 0.1954 |
| 5 | Fine-tune | 93.81% | 0.1576 | 93.60% | 0.1769 |

### M04

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 73.61% | 0.6384 | 85.20% | 0.3723 |
| 2 | Head | 87.25% | 0.3569 | 88.80% | 0.2997 |
| 3 | Fine-tune | 89.13% | 0.2945 | 90.00% | 0.2279 |
| 4 | Fine-tune | 91.73% | 0.2195 | 92.80% | 0.1871 |
| 5 | Fine-tune | 93.32% | 0.1742 | 93.07% | 0.1788 |

### M05

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 73.61% | 0.6321 | 84.40% | 0.3910 |
| 2 | Head | 86.50% | 0.3542 | 88.27% | 0.3000 |
| 3 | Fine-tune | 87.93% | 0.3077 | 90.27% | 0.2332 |
| 4 | Fine-tune | 92.44% | 0.2028 | 91.87% | 0.2063 |
| 5 | Fine-tune | 93.75% | 0.1661 | 91.33% | 0.1989 |
| 6 | Fine-tune | 95.18% | 0.1313 | 91.07% | 0.2146 |
| 7 | Fine-tune | 95.69% | 0.1127 | 93.07% | 0.1642 |

### R01

| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---|---:|---:|---:|---:|
| 1 | Head | 81.14% | 0.4650 | 90.27% | 0.2620 |
| 2 | Head | 90.21% | 0.2589 | 90.27% | 0.2580 |
| 3 | Fine-tune | 91.93% | 0.2173 | 93.73% | 0.1890 |
| 4 | Fine-tune | 94.92% | 0.1297 | 94.27% | 0.1481 |
| 5 | Fine-tune | 96.46% | 0.0866 | 94.40% | 0.1674 |

## Tái lập và suy luận

- 6.18.58.1-microsoft-standard-WSL2, Python 3.12.3, TensorFlow 2.19.1, Keras 3.9.2, CPU, chính xác số `float32`.
- 6.18.58.1-microsoft-standard-WSL2, Python 3.12.3, TensorFlow 2.19.1, Keras 3.9.2, NVIDIA GeForce RTX 3050 6GB Laptop GPU, chính xác số `mixed_float16`.

Chạy từ thư mục gốc repo.

```bash
python -m pip install "tensorflow[and-cuda]==2.19.1" "keras==3.9.2" pillow
CUDA_VISIBLE_DEVICES=-1 python -m fruit_classfication.src.train_cnn --run M00
python -m fruit_classfication.src.train_cnn --run M01 --run M02 --run M03 --run M04 --run M05 --run R01
python -m fruit_classfication.src.train_cnn --finalize
```

Mô hình xuất ở float32 và tích hợp bước chuẩn hóa theo backbone. Nạp bằng `keras.models.load_model(path, compile=False)`, đưa vào batch RGB 224 × 224 với pixel trong `[0, 255]`, rồi lấy `argmax` trên ba xác suất theo thứ tự `Buoi`, `Hong`, `dudu`.
