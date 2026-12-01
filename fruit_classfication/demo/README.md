# T11 · Demo Gradio phân loại trái cây

Upload một ảnh → chọn model (**CNN ResNet50** mặc định, **YOLOv5s-cls**, hoặc **so sánh cả hai**) → app trả nhãn và xác suất của 3 lớp Bưởi / Hồng / Đu đủ, kèm thời gian suy luận. Khi xác suất cao nhất < 0.7, app vẫn hiện dự đoán nhưng thêm dòng ⚠️ *không chắc chắn* (ngưỡng lấy từ `reports/comparison.md` mục 5.3). Chạy hoàn toàn trên CPU.

## Chạy trên Windows (PowerShell)

Mọi lệnh chạy từ **thư mục gốc repo** (chỗ có `fruit_classfication/`).

```powershell
# 1. Tạo venv (Python 3.10–3.12). Bỏ qua nếu đã có venv của dự án.
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1        # lỗi "running scripts is disabled" -> chạy: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Cài thư viện (lần đầu ~5–10 phút, torch + tensorflow khá nặng)
pip install -r fruit_classfication/demo/requirements.txt

# 3. Lấy model CNN (95 MB, đang nằm ở branch feat/cnn-finetuning, chưa merge)
git fetch origin feat/cnn-finetuning
git checkout origin/feat/cnn-finetuning -- fruit_classfication/models/cnn_best.keras
git restore --staged fruit_classfication/models/cnn_best.keras   # chỉ lấy file về máy, không đưa vào commit

# 4. Chạy
python fruit_classfication/demo/app.py
```

Trình duyệt tự mở `http://127.0.0.1:7860`. Lần bấm đầu tiên với mỗi model sẽ chậm vài giây vì app mới nạp model lúc đó (thêm `--preload` để nạp sẵn khi khởi động). Lần đầu dùng YOLO, app tự `git clone` repo `ultralytics/yolov5` vào thư mục **cạnh** repo dự án (`..\yolov5`), nên máy cần có `git`. Nếu đã có repo yolov5 ở chỗ khác (vd từ T09), chỉ đường dẫn bằng `--yolov5-dir`.

## Tuỳ chọn

| Tham số | Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|---|
| `--cnn` | `CNN_MODEL_PATH` | `models/cnn_best.keras` | file model CNN |
| `--yolo` | `YOLO_MODEL_PATH` | `models/yolov5_cls_best.pt` | checkpoint YOLO, đổi khi YOLO được train lại (T08) |
| `--yolov5-dir` | `YOLOV5_DIR` | `../yolov5` | repo ultralytics/yolov5 |
| | `CNN_CONF_THRESHOLD`, `YOLO_CONF_THRESHOLD` | `0.7` | ngưỡng cảnh báo không chắc chắn |
| `--share` | | tắt | tạo link public `*.gradio.live` (72 giờ) để gửi cho người khác / chiếu lúc thuyết trình |
| `--host 0.0.0.0` | | `127.0.0.1` | cho máy khác cùng mạng LAN truy cập |
| `--preload` | | tắt | nạp cả 2 model ngay khi khởi động |

Ví dụ thử checkpoint YOLO mới: `python fruit_classfication/demo/app.py --yolo D:\runs\train-cls\exp\weights\best.pt`

## Thiết kế và lưu ý

- **Tiền xử lý giống hệt lúc đánh giá (T09)**, vì đó là cách mỗi model được train. CNN: resize bilinear thẳng 224×224 (méo tỉ lệ), pixel 0–255, model tự chuẩn hoá. YOLO: dùng chính `classify_transforms` của repo yolov5 (center-crop vuông → 224 → chuẩn hoá ImageNet). Đã kiểm chứng: chạy hàm dự đoán của app trên 755 ảnh test ra đúng accuracy của T09 (CNN 94.70%, YOLO 88.74%; clean test 93.08% / 81.25%).
- Ảnh ví dụ trong `examples.txt` chọn từ **clean test** (ảnh YOLO chưa thấy lúc train), gồm 2 ảnh/lớp hai model cùng đúng và 1 ảnh đu đủ mà YOLO đoán nhầm thành hồng, để thấy chế độ so sánh.
- Model chỉ biết 3 lớp: ảnh không phải bưởi/hồng/đu đủ (hay ảnh không có quả) vẫn bị gán vào một lớp, đôi khi với xác suất cao. Cảnh báo < 0.7 chỉ giảm, không loại bỏ được trường hợp này.
- CNN đọc ảnh bằng TensorFlow (bỏ qua EXIF), YOLO đọc bằng OpenCV (xoay theo EXIF). Ảnh chụp điện thoại dọc có thể bị hai model nhìn với hướng khác nhau. Giữ nguyên vì đây đúng là cách hai model nhìn ảnh khi train/đánh giá.
- `torch.load(..., weights_only=False)` cần để nạp checkpoint YOLOv5, nhưng pickle có thể chạy code tuỳ ý: chỉ trỏ `--yolo` vào file do nhóm tự train.
