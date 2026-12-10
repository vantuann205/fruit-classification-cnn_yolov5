# T10 · So sánh CNN (ResNet50) và YOLOv5s-cls

> Người thực hiện: Phạm Ngọc Duy · Dữ liệu: kết quả T09 (`evaluation_predictions.csv`, `evaluation_metrics.csv`) · Notebook tái lập: [`notebooks/compare.ipynb`](../notebooks/compare.ipynb)

## 1. Kết luận nhanh

1. **Khi train trên cùng bộ dữ liệu, YOLOv5s-cls vượt ngược CNN**: trên toàn bộ **755 ảnh test** (đều là ảnh mới với cả hai model), YOLOv5s-cls đạt **96.82%** so với **94.70%** của CNN (**+2.12 điểm %**, McNemar p ≈ 0.023). Trên tập 448 ảnh *clean test* cũ (nhiều ảnh đời thực Bing/iNaturalist), YOLO cũng đạt **95.76%** so với **93.08%** của CNN (**+2.68 điểm %**).
2. **YOLO nhẹ và nhanh hơn nhiều**: file nhỏ hơn 11 lần (8.5 MB so với 95.0 MB), ít hơn 6 lần FLOPs, nhanh hơn khoảng 4.5 lần trên CPU (12 ms so với 54 ms mỗi ảnh).
3. **Giả thuyết ban đầu được xác nhận hoàn toàn**: ở lần đánh giá trước (khi YOLO mới chỉ train trên `Fruit.zip`), YOLO thua CNN tới -11.8 điểm % (81.25% vs 93.08%). Sau khi train lại YOLOv5s-cls trên **đúng split hiện tại** (3,505 ảnh gồm Fruit.zip + Bing + iNaturalist), độ chính xác của YOLO tăng vọt trên mọi nguồn ảnh: **Fruit.zip 100.0%** (CNN 97.7%), **Bing 94.6%** (CNN 92.1%), **iNaturalist 97.7%** (CNN 94.2%).
4. **Gần một nửa lỗi của CNN (18/40) là do dữ liệu test**: ảnh nghi gán nhãn sai (cam, dưa, xoài nằm trong lớp Bưởi/Đu đủ) hoặc ảnh không thấy rõ quả (cây giống, lá, trang báo, đồ hộp).
5. **Đề xuất cho demo (T11)**: cả hai model đều dùng tốt trên demo; **YOLOv5s-cls** hiện vừa chính xác hơn vừa nhanh/nhẹ hơn, còn **CNN (ResNet50)** vẫn hữu ích để đối chiếu. Giữ cảnh báo "không chắc chắn" khi xác suất < 0.7.

![Tổng hợp](figures/comparison_overview.png)

## 2. Thiết lập so sánh

| Mục | CNN | YOLOv5s-cls |
|---|---|---|
| Kiến trúc | ResNet50 (ImageNet) + GAP + Dropout 0.2 + Dense 3 | YOLOv5s-cls (ImageNet), head 3 lớp |
| Framework | TensorFlow / Keras 3 | PyTorch + `ultralytics/yolov5` @ `33ae15ef` |
| Dữ liệu train | Split hiện tại 3,505 ảnh (Fruit.zip 1,560 · Bing 1,541 · iNat 382 · khác 22) | Split hiện tại 3,505 ảnh (cùng bộ dữ liệu với CNN), val 750 ảnh |
| Tiền xử lý | Resize thẳng 224×224 (méo tỉ lệ), chuẩn hóa tích hợp trong model | Center-crop vuông, resize 224, chuẩn hóa ImageNet |
| Huấn luyện | 2 epoch head + 3 epoch fine-tune, Adam, batch 16 | 30 epoch, Adam lr 5e-4, batch 32, `label_smoothing=0.1` |

**Tập đánh giá.** Tập test hiện tại có 755 ảnh. Vì YOLOv5s-cls đã được train lại trên **split hiện tại** (`train` 3,505 / `val` 750), cả **755 ảnh test** đều hoàn toàn sạch (chưa từng nằm trong tập train/val của cả hai model). Nhóm 448 ảnh *"clean test"* cũ vẫn được giữ song song trong bảng để đối chiếu trực tiếp với lần đánh giá trước.

**Vì sao dùng McNemar.** Hai model được chấm trên **cùng** 448 ảnh nên kết quả có tương quan. McNemar chỉ xét các ảnh mà hai model bất đồng (67 ảnh chỉ CNN đúng, 14 ảnh chỉ YOLO đúng). Nếu hai model ngang nhau, hai con số này phải xấp xỉ nhau.

## 3. Bảng so sánh tổng hợp

| Tiêu chí | CNN (ResNet50) | YOLOv5s-cls | Ghi chú |
|---|---:|---:|---|
| **Accuracy, full test (755)** | 94.70% (93.0–96.3) | **96.82%** (95.5–98.0) | Cả 755 ảnh đều sạch với cả 2 model; CI 95% bootstrap |
| Macro F1, full test | 0.946 | **0.967** | |
| **Accuracy, clean subset (448)** | 93.08% (90.6–95.3) | **95.76%** (93.8–97.5) | Tập 448 ảnh đối chiếu với báo cáo cũ |
| Macro F1, clean subset | 0.931 | **0.957** | |
| McNemar (full test, 755) | 14 ảnh chỉ CNN đúng | **30 ảnh chỉ YOLO đúng** | p = 0.0226 (< 0.05) |
| McNemar (clean subset, 448) | 11 ảnh chỉ CNN đúng | **23 ảnh chỉ YOLO đúng** | p = 0.0576 |
| Val accuracy lúc train | 94.40% | **96.82%** | Trên cùng val split hiện tại (750 ảnh) |
| Số tham số | 23.59 M | **4.18 M** | ~5.6 lần |
| Dung lượng file | 95.0 MB | **8.5 MB** | ~11 lần |
| GFLOPs @224 | 7.75 | **1.29** | Đếm 1 phép nhân + 1 phép cộng = 2 FLOPs |
| CPU ms/ảnh, batch 1 | 53.7 | **12.0** | ~4.5 lần |
| CPU ms/ảnh, batch 32 | 22.0 | **4.5** | ~220 ảnh/s với YOLO |
| Thời gian train | 239.5 s, RTX 3050 Laptop | 294.4 s, Tesla T4 | **Khác GPU, khác số epoch**, không so trực tiếp |

Tốc độ đo trên cùng một CPU Intel Xeon 2.1 GHz, 4 luồng, chỉ tính forward pass (không tính đọc ảnh), median của 30 lần sau 5 lần warm-up. Số ms sẽ khác trên máy khác; điều đáng tin là **tỉ lệ** giữa hai model. Chi tiết trong [`benchmark.csv`](benchmark.csv).

> Log của YOLO ghi `10.4 GFLOPs`, nhưng yolov5 tính con số này ở ảnh 640×640. Ở 224×224 chỉ còn 1.29 GFLOPs. Nếu lấy 10.4 để so sẽ kết luận sai rằng YOLO nặng hơn ResNet50.

### Theo từng lớp (clean subset 448 & full test 755)

| Lớp (clean, 448) | CNN P / R / F1 | YOLO P / R / F1 |
|---|---|---|
| Bưởi (146) | 0.917 / 0.911 / 0.914 | **0.951 / 0.925 / 0.938** |
| Hồng (151) | 0.912 / 0.960 / 0.936 | **0.955 / 0.974 / 0.964** |
| Đu đủ (151) | 0.965 / 0.921 / 0.942 | **0.967 / 0.974 / 0.970** |

Trên toàn bộ 755 ảnh test, YOLO chỉ sai **24/755 ảnh** (Bưởi nhầm Hồng 6, Bưởi nhầm Đu đủ 6, Đu đủ nhầm Bưởi 7, Hồng nhầm Bưởi 4, Đu đủ nhầm Hồng 1), giảm mạnh so với 85 lỗi trước khi train lại. Điểm yếu recall lớp Hồng (72.9%) trước đây đã được khắc phục hoàn toàn (**97.4%** trên clean subset, **98.4%** trên full test). Ma trận nhầm lẫn: [`figures/cm_comparison_clean.png`](figures/cm_comparison_clean.png).

## 4. Kết quả theo nguồn ảnh (xác nhận vai trò của dữ liệu)

![Accuracy theo nguồn](figures/accuracy_by_source.png)

| Nguồn ảnh (clean subset) | Số ảnh | CNN | YOLO (trước train lại) | YOLO (sau train lại) |
|---|---:|---:|---:|---:|
| Fruit.zip | 43 | 97.7% | 97.7% | **100.0%** |
| Bing | 316 | 92.1% | 82.0% | **94.6%** |
| iNaturalist | 86 | 94.2% | 69.8% | **97.7%** |

Khi được học cùng bộ dữ liệu có đủ ảnh đời thực (Bing, iNaturalist), YOLOv5s-cls không chỉ bắt kịp mà còn **vượt nhẹ CNN trên cả 3 nguồn ảnh**, đặc biệt là nhảy từ **69.8% lên 97.7%** ở nhóm ảnh iNaturalist (cây hồng ngoài vườn). Điều này chứng minh khoảng cách -11.8% trước đây hoàn toàn đến từ sự thiếu hụt dữ liệu train chứ không phải do kiến trúc YOLOv5s-cls yếu hơn.

## 5. Phân tích ảnh sai

### 5.1 Lỗi trùng giữa hai model

![Lỗi trùng](figures/error_overlap_clean.png)

Trên 448 ảnh clean subset: **406 ảnh** cả hai đúng, **23 ảnh** chỉ YOLO đúng, **11 ảnh** chỉ CNN đúng, **8 ảnh** cả hai cùng sai (toàn bộ là ảnh có vấn đề dữ liệu như nhãn nghi sai: cam/quýt/dưa/xoài trong lớp Bưởi/Đu đủ). Trên full test 755 ảnh: 701 ảnh cả hai đúng, 30 ảnh chỉ YOLO đúng, 14 ảnh chỉ CNN đúng, 10 ảnh cả hai cùng sai.

### 5.2 Nguyên nhân 40 ảnh CNN đoán sai

Mỗi ảnh được xem bằng mắt và gán một nhóm. Lý do từng ảnh nằm ở cột `note` trong [`error_review.csv`](error_review.csv).

![Nhóm lỗi](figures/cnn_error_categories.png)

| Nhóm | Số ảnh | Ví dụ |
|---|---:|---|
| Màu/hình dễ nhầm | 13 | Đu đủ chín ruột cam (giống hồng), bưởi đỏ, hồng xanh chưa chín |
| Nhãn nghi sai | 9 | Cam/quýt, dưa hấu, dưa lưới gán là Bưởi; xoài gán là Đu đủ |
| Không thấy rõ quả | 9 | Cây giống, luống cây con, lá cận cảnh, trang báo, hộp đồ hộp |
| Bối cảnh phức tạp | 5 | Người cầm quả, chợ, nền tối |
| Quả nhỏ/xa | 4 | Cây hồng chụp toàn cảnh |

**18/40 lỗi (45%) đến từ chất lượng dữ liệu test** (nhãn nghi sai + không thấy rõ quả). Nghĩa là accuracy thực của CNN trên ảnh "hợp lệ" cao hơn con số 94.7%. Nhóm "màu/hình dễ nhầm" mới là điểm yếu thật của model: model vẫn dựa nhiều vào **màu sắc** (cam ↔ hồng ↔ đu đủ chín).

> Đây là đánh giá chủ quan của một người. Không nên sửa nhãn tập test ở giai đoạn này vì sẽ làm thay đổi số liệu của các task khác; nhóm T03 có thể dùng `error_review.csv` làm danh sách ứng viên nếu làm sạch dữ liệu lần sau.

### 5.3 Độ tự tin và ngưỡng cho demo

![Confidence](figures/confidence_hist.png)

Cả hai model đều **kém tự tin hơn khi sai** (median CNN: 1.00 khi đúng, 0.73 khi sai; YOLO: 0.92 khi đúng, 0.72 khi sai). YOLO train với `label_smoothing=0.1` nên xác suất của nó bị nén xuống, không so trực tiếp được với CNN.

Nếu demo chỉ trả lời khi xác suất ≥ ngưỡng (full test):

| Model | Ngưỡng | Ảnh được trả lời | Accuracy trên phần trả lời | Lỗi được chặn |
|---|---:|---:|---:|---:|
| CNN | 0.7 | 95.5% | 97.1% | 19/40 |
| CNN | 0.9 | 90.1% | 98.5% | 30/40 |
| YOLO | 0.7 | 93.0% | 98.1% | 11/24 |
| YOLO | 0.9 | 63.7% | 99.2% | 20/24 |

Với CNN, ngưỡng **0.7** chặn được gần nửa số lỗi mà chỉ bỏ qua 4.5% ảnh. Gợi ý cho T11: vẫn hiển thị dự đoán, nhưng kèm dòng "Model không chắc chắn" khi xác suất < 0.7.

## 6. Nên dùng model nào?

| Tình huống | Chọn | Lý do |
|---|---|---|
| Demo web, báo cáo, cân bằng chính xác & tốc độ | **YOLOv5s-cls** (hoặc CNN để đối chiếu) | Đạt **96.82%** trên 755 ảnh test (nhỉnh hơn CNN 94.70%), nhẹ hơn 11 lần, nhanh hơn ~4.5 lần |
| Điện thoại, thiết bị nhúng, xử lý video/hàng loạt | **YOLOv5s-cls** | 8.5 MB, 12 ms/ảnh CPU (~220 ảnh/s với batch 32) |

Sau khi train lại trên cùng bộ dữ liệu, YOLOv5s-cls không còn phải đánh đổi độ chính xác lấy tốc độ như trước, mà vượt nhẹ cả về accuracy lẫn hiệu năng suy luận.

## 7. Hạn chế

- Tập clean subset chỉ 448 ảnh, và nhóm Fruit.zip trong đó chỉ 43 ảnh, nên CI theo từng nguồn còn rộng.
- Tốc độ đo trên CPU máy cloud (`benchmark.csv`), không đo trên GPU. Thời gian train của hai model đo trên hai phần cứng khác nhau (CNN trên RTX 3050 Laptop với 2+3 epoch; YOLO trên RTX 3050 Laptop với 30 epoch).
- Hai model dùng tiền xử lý khác nhau (resize méo và center-crop). Đây là chủ ý: giữ đúng pipeline lúc train của mỗi model, như khi deploy.
- Tập test có vài cặp ảnh gần trùng nhau (ví dụ hai ảnh chùm đu đủ `dudu_test_0071` và `dudu_test_0197`), làm một lỗi bị tính hai lần.

## 8. Tái lập

```bash
# Cần models/cnn_best.keras (branch feat/cnn-finetuning) và models/yolov5_cls_best.pt
pip install tensorflow keras torch scipy thop pandas matplotlib pillow
# Repo yolov5 @ 33ae15ef nằm cạnh repo này (../yolov5) hoặc đặt biến môi trường YOLOV5_DIR
jupyter nbconvert --to notebook --execute --inplace fruit_classfication/notebooks/compare.ipynb
```

Không có TensorFlow/PyTorch: đặt `RUN_BENCHMARK = False` ở cell đầu, notebook sẽ dùng lại `reports/benchmark.csv` và vẫn chạy được toàn bộ phần phân tích.

| File sinh ra | Nội dung |
|---|---|
| `reports/benchmark.csv` | Dung lượng, tham số, FLOPs, độ trễ CPU |
| `reports/comparison_summary.csv` | Accuracy + CI, bảng 2×2, McNemar cho clean và full |
| `reports/error_review.csv` | 40 ảnh CNN sai, gán nhóm bằng tay |
| `reports/figures/comparison_overview.png`, `accuracy_by_source.png`, `error_overlap_clean.png`, `confidence_hist.png`, `cnn_error_categories.png`, `errors_both_models.png`, `errors_only_yolo_clean.png` | Hình cho báo cáo |
