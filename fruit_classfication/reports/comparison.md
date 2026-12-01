# T10 · So sánh CNN (ResNet50) và YOLOv5s-cls

> Người thực hiện: Phạm Ngọc Duy · Dữ liệu: kết quả T09 (`evaluation_predictions.csv`, `evaluation_metrics.csv`) · Notebook tái lập: [`notebooks/compare.ipynb`](../notebooks/compare.ipynb)

## 1. Kết luận nhanh

1. **CNN chính xác hơn rõ rệt**: 93.1% so với 81.3% trên 448 ảnh test sạch, chênh **+11.8 điểm %** (CI 95%: 8.0 đến 15.6). Kiểm định McNemar p ≈ 1.9e-9, nên chênh lệch này không phải do may rủi.
2. **YOLO nhẹ và nhanh hơn nhiều**: file nhỏ hơn 11 lần (8.5 MB so với 95.0 MB), ít hơn 6 lần FLOPs, nhanh hơn khoảng 4.5 lần trên CPU (12 ms so với 54 ms mỗi ảnh).
3. **Phần lớn khoảng cách accuracy đến từ dữ liệu train, không phải kiến trúc.** Checkpoint YOLO hiện tại chỉ được train trên `Fruit.zip`, chưa từng thấy ảnh Bing và iNaturalist. Trên 43 ảnh `Fruit.zip` mà cả hai model đều chưa thấy, **hai model hòa nhau 97.7%**. YOLO chỉ tụt mạnh trên ảnh Bing (82.0%) và iNaturalist (69.8%).
4. **Gần một nửa lỗi của CNN (18/40) là do dữ liệu test**: ảnh nghi gán nhãn sai (cam, dưa, xoài nằm trong lớp Bưởi/Đu đủ) hoặc ảnh không thấy rõ quả (cây giống, lá, trang báo, đồ hộp).
5. **Đề xuất cho demo (T11)**: dùng CNN làm model mặc định, hiển thị cảnh báo "không chắc chắn" khi xác suất < 0.7. Kết luận về YOLO chỉ là **tạm thời** cho đến khi T08 train lại YOLO trên split hiện tại.

![Tổng hợp](figures/comparison_overview.png)

## 2. Thiết lập so sánh

| Mục | CNN | YOLOv5s-cls |
|---|---|---|
| Kiến trúc | ResNet50 (ImageNet) + GAP + Dropout 0.2 + Dense 3 | YOLOv5s-cls (ImageNet), head 3 lớp |
| Framework | TensorFlow / Keras 3 | PyTorch + `ultralytics/yolov5` @ `33ae15ef` |
| Dữ liệu train | Split hiện tại 3,505 ảnh (Fruit.zip 1,560 · Bing 1,541 · iNat 382 · khác 22) | Split cũ từ `Fruit.zip` (2,699 ảnh), **không có Bing/iNat** |
| Tiền xử lý | Resize thẳng 224×224 (méo tỉ lệ), chuẩn hóa tích hợp trong model | Center-crop vuông, resize 224, chuẩn hóa ImageNet |
| Huấn luyện | 2 epoch head + 3 epoch fine-tune, Adam, batch 16 | 30 epoch, Adam lr 5e-4, batch 32, `label_smoothing=0.1` |

**Tập đánh giá.** Tập test hiện tại có 755 ảnh, nhưng 307 ảnh trong đó nằm trong train/val cũ của YOLO (xem T09, mục 3 của `evaluate.ipynb`). So sánh chính dùng **448 ảnh "clean"** mà YOLO chưa từng thấy. Số trên full test chỉ để tham khảo vì nó **thổi phồng** YOLO (trên 307 ảnh bị rò rỉ, YOLO đạt 99.7%).

**Vì sao dùng McNemar.** Hai model được chấm trên **cùng** 448 ảnh nên kết quả có tương quan. McNemar chỉ xét các ảnh mà hai model bất đồng (67 ảnh chỉ CNN đúng, 14 ảnh chỉ YOLO đúng). Nếu hai model ngang nhau, hai con số này phải xấp xỉ nhau.

## 3. Bảng so sánh tổng hợp

| Tiêu chí | CNN (ResNet50) | YOLOv5s-cls | Ghi chú |
|---|---:|---:|---|
| **Accuracy, clean (448)** | **93.08%** (90.6–95.3) | 81.25% (77.7–84.8) | Khoảng trong ngoặc: bootstrap CI 95% |
| Macro F1, clean | **0.931** | 0.810 | |
| Accuracy, full test (755) | 94.70% | 88.74% | YOLO bị thổi phồng do rò rỉ |
| McNemar (clean) | 67 ảnh chỉ CNN đúng | 14 ảnh chỉ YOLO đúng | p = 1.9e-9 |
| Val accuracy lúc train | 94.40% | 99.31% | Val của YOLO là val cũ, cùng nguồn Fruit.zip, nên cao hơn thực tế |
| Số tham số | 23.59 M | **4.18 M** | ~5.6 lần |
| Dung lượng file | 95.0 MB | **8.5 MB** | ~11 lần |
| GFLOPs @224 | 7.75 | **1.29** | Đếm 1 phép nhân + 1 phép cộng = 2 FLOPs |
| CPU ms/ảnh, batch 1 | 53.7 | **12.0** | ~4.5 lần |
| CPU ms/ảnh, batch 32 | 22.0 | **4.5** | ~220 ảnh/s với YOLO |
| Thời gian train | 239.5 s, RTX 3050 Laptop | 294.4 s, Tesla T4 | **Khác GPU, khác số epoch**, không so trực tiếp |

Tốc độ đo trên cùng một CPU Intel Xeon 2.1 GHz, 4 luồng, chỉ tính forward pass (không tính đọc ảnh), median của 30 lần sau 5 lần warm-up. Số ms sẽ khác trên máy khác; điều đáng tin là **tỉ lệ** giữa hai model. Chi tiết trong [`benchmark.csv`](benchmark.csv).

> Log của YOLO ghi `10.4 GFLOPs`, nhưng yolov5 tính con số này ở ảnh 640×640. Ở 224×224 chỉ còn 1.29 GFLOPs. Nếu lấy 10.4 để so sẽ kết luận sai rằng YOLO nặng hơn ResNet50.

### Theo từng lớp (clean)

| Lớp | CNN P / R / F1 | YOLO P / R / F1 |
|---|---|---|
| Bưởi (146) | 0.917 / 0.911 / 0.914 | 0.770 / 0.781 / 0.776 |
| Hồng (151) | 0.912 / 0.960 / 0.936 | 0.859 / **0.729** / 0.789 |
| Đu đủ (151) | 0.965 / 0.921 / 0.942 | 0.814 / 0.927 / 0.867 |

Điểm yếu lớn nhất của YOLO là **recall lớp Hồng (72.9%)**: 27 ảnh hồng bị đoán thành bưởi, 14 ảnh thành đu đủ. Lỗi phổ biến thứ hai là bưởi bị đoán thành đu đủ (18 ảnh). CNN cân bằng hơn, lỗi nhiều nhất là bưởi thành hồng (10 ảnh). Ma trận nhầm lẫn: [`figures/cm_comparison_clean.png`](figures/cm_comparison_clean.png).

## 4. Vì sao YOLO thua: do dữ liệu, không hẳn do kiến trúc

![Accuracy theo nguồn](figures/accuracy_by_source.png)

| Nguồn ảnh (clean) | Số ảnh | CNN | YOLO | CNN đã học nguồn này? | YOLO đã học? |
|---|---:|---:|---:|:-:|:-:|
| Fruit.zip | 43 | 97.7% | 97.7% | Có | Có |
| Bing | 316 | 92.1% | 82.0% | Có (1,541 ảnh) | **Không** |
| iNaturalist | 86 | 94.2% | **69.8%** | Có (382 ảnh) | **Không** |

Ảnh `Fruit.zip` chủ yếu là quả đơn lẻ, nền đơn giản. Ảnh Bing và iNaturalist là ảnh đời thực: quả trên cây, quả bổ đôi, chợ, vườn. YOLO chưa từng được học kiểu ảnh này nên tụt mạnh, đặc biệt là ảnh iNaturalist (hầu hết là **cây hồng ngoài vườn**, giải thích vì sao recall lớp Hồng thấp).

Trên 43 ảnh Fruit.zip, hai model hòa nhau. Con số này quá nhỏ để kết luận hai kiến trúc ngang nhau, nhưng đủ để thấy **không thể quy toàn bộ 11.8 điểm % cho kiến trúc**. So sánh công bằng cần YOLO được train lại trên đúng split hiện tại (T08).

Mẫu ảnh clean mà chỉ YOLO sai: [`figures/errors_only_yolo_clean.png`](figures/errors_only_yolo_clean.png). Các kiểu lặp lại:

- **Cây hồng ngoài vườn**, quả nhỏ màu cam giữa tán lá → YOLO đoán Bưởi hoặc Đu đủ.
- **Bưởi đỏ, múi bưởi đã bóc** có màu hồng cam → YOLO đoán Hồng.
- **Bưởi xanh chụp chồng đống** → YOLO đoán Đu đủ.

Một yếu tố phụ: YOLO center-crop ảnh về hình vuông, nên ở ảnh ngang hoặc ảnh ghép, phần quả ở mép có thể bị cắt mất.

## 5. Phân tích ảnh sai

### 5.1 Lỗi trùng giữa hai model

![Lỗi trùng](figures/error_overlap_clean.png)

Trên 448 ảnh clean: 350 ảnh cả hai đúng, 67 ảnh chỉ YOLO sai, 14 ảnh chỉ CNN sai, **17 ảnh cả hai cùng sai**. Cả 17 ảnh này đều là ảnh khó hoặc có vấn đề dữ liệu ([`figures/errors_both_models.png`](figures/errors_both_models.png)): cam và dưa hấu nằm trong lớp Bưởi, hộp đu đủ đóng hộp, khay cây giống, trang báo, đu đủ bổ đôi trong video tối.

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

Cả hai model đều **kém tự tin hơn khi sai** (median CNN: 1.00 khi đúng, 0.73 khi sai; YOLO: 0.92 khi đúng, 0.66 khi sai). YOLO train với `label_smoothing=0.1` nên xác suất của nó bị nén xuống, không so trực tiếp được với CNN.

Nếu demo chỉ trả lời khi xác suất ≥ ngưỡng (full test):

| Model | Ngưỡng | Ảnh được trả lời | Accuracy trên phần trả lời | Lỗi được chặn |
|---|---:|---:|---:|---:|
| CNN | 0.7 | 95.5% | 97.1% | 19/40 |
| CNN | 0.9 | 90.1% | 98.5% | 30/40 |
| YOLO | 0.7 | 84.8% | 94.2% | 48/85 |
| YOLO | 0.9 | 54.6% | 98.1% | 77/85 |

Với CNN, ngưỡng **0.7** chặn được gần nửa số lỗi mà chỉ bỏ qua 4.5% ảnh. Gợi ý cho T11: vẫn hiển thị dự đoán, nhưng kèm dòng "Model không chắc chắn" khi xác suất < 0.7.

## 6. Nên dùng model nào?

| Tình huống | Chọn | Lý do |
|---|---|---|
| Demo web, báo cáo, cần chính xác | **CNN** | +11.8 điểm % trên ảnh thực tế; 54 ms/ảnh trên CPU vẫn đủ nhanh cho upload từng ảnh |
| Điện thoại, thiết bị nhúng, xử lý video/hàng loạt | YOLO (sau khi train lại) | Nhỏ hơn 11 lần, nhanh hơn ~4.5 lần |

Trade-off: CNN đổi tốc độ và dung lượng lấy độ chính xác. Với sản phẩm cuối của nhóm (web upload một ảnh), độ trễ 54 ms không phải nút thắt, còn file 95 MB chỉ tải một lần khi khởi động server. Vì vậy chọn CNN là hợp lý.

## 7. Hạn chế

- **YOLO chưa được train trên split hiện tại.** Toàn bộ kết luận về accuracy của YOLO là tạm thời. Khi T08 xong, chạy lại `evaluate.ipynb` rồi `compare.ipynb`; mọi bảng số và hình sẽ cập nhật theo. Riêng phần 5.2 (gán nhóm lỗi) chỉ phụ thuộc CNN.
- Tập clean chỉ 448 ảnh, và nhóm Fruit.zip trong đó chỉ 43 ảnh, nên CI rộng.
- Tốc độ đo trên CPU máy cloud, không đo trên GPU. Thời gian train của hai model đo trên hai GPU khác nhau và số epoch khác nhau.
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
