# Prototype nhận dạng biển số từ ảnh — HOG + SVM

Project ME4201 – HK261 dùng xử lý ảnh cổ điển để tìm biển, tách ký tự và nhận dạng
bằng SVM. Code chia thành các hàm nhỏ, có docstring tiếng Việt. Chỉ xử lý **ảnh**.

## 1. Chạy ngay

Môi trường Pixi và model đã được chuẩn bị trong project:

```bash
pixi install --locked
pixi run gui
```

Trong GUI: **Chọn ảnh → Nhận dạng → xem kết quả/các bước → Lưu kết quả**.
Model `models/ocr_svm.xml` được nạp mặc định. Có thể thử ảnh
`data/images/0003_07398_b.jpg`, kết quả mẫu: `59V107473`.

Các lệnh hữu ích, chạy tại thư mục gốc:

```bash
# Kiểm tra ảnh và nhãn
pixi run audit

# Chạy một ảnh, xuất JSON/CSV và ảnh trung gian
pixi run python -m src run data/images/0003_07398_b.jpg --output outputs/demo

# Huấn luyện lại model từ crop train đã duyệt
pixi run train

# Đánh giá toàn bộ tập test và chạy kiểm thử
pixi run evaluate
pixi run test

# Đóng gói giao diện cho Linux
pixi run build
dist/PlateOCR/PlateOCR
```

Nếu terminal chưa nhận Pixi: `source ~/.bashrc`. Không chạy bằng Python hệ thống
nếu muốn đúng môi trường đã khóa trong `pixi.lock` (đặc biệt PySide6/OpenCV).

## 2. Cấu trúc dễ quản lý

```text
src/
├── detect.py       # Tiền xử lý, tìm contour, chọn và nắn biển
├── segment.py      # Threshold, chia dòng, tách/chuẩn hóa ký tự
├── ocr.py          # HOG, augmentation, gọi SVM, ghép chữ và hậu xử lý
├── svm.py          # Train/predict SVM từ đặc trưng, lưu/nạp model
├── pipeline.py     # Ghép các bước và xuất kết quả
├── dataset.py      # Audit, chia tập, tạo/duyệt crop, đánh giá
├── __main__.py     # Các lệnh CLI, mỗi lệnh một hàm
└── __init__.py

gui/main.py         # GUI PySide6, train chạy tiến trình riêng
models/             # ocr_svm.xml và metadata ocr_svm.xml.json
data/               # Ảnh, nhãn, splits và bộ crop có nguồn gốc
outputs/            # Demo, báo cáo train/validation/test, ảnh GUI
report/             # Kết quả và hạn chế prototype
tests/              # Kiểm thử dữ liệu, hình học, SVM, tích hợp
```

Thứ tự nên đọc: `PlatePipeline.process()` → `detect_plate()` → `segment_chars()`
→ `SVMRecognizer.recognize()`. Các cấu hình/kết quả nằm ngay trong module phụ trách.
Chi tiết thuật toán: [PIPELINE.md](PIPELINE.md).
Kết quả segmentation đã dùng để chọn biển được pipeline dùng lại; chỉ tách lại
khi chọn cấu hình segment khác mặc định.

| Module | Các hàm quan trọng và nhiệm vụ |
|---|---|
| `detect.py` | `preprocess`: ROI/CLAHE; `make_masks`: cạnh/vùng sáng; `find_candidates`: contour; `choose_candidate`: kiểm tra bố cục; `rectify_plate`: nắn biển. |
| `segment.py` | `threshold_plate`: nhị phân; `split_lines`: tìm khoảng cách hai dòng; `extract_characters`: lấy thành phần chữ, bỏ viền hẹp sát mép; `normalize_character`: giữ tỷ lệ, về 32×48. |
| `ocr.py` | `features`: HOG; `train`: chuẩn bị mẫu và gọi SVM; `predict`: đổi nhãn số thành ký tự; `recognize`: ghép dòng; `postprocess`: chuẩn hóa; `save/load`: gọi SVM và kiểm tra cấu hình HOG. |
| `svm.py` | `train_svm`: train SVM tuyến tính; `predict_svm`: dự đoán nhãn số; `save_svm/load_svm`: lưu/nạp XML và metadata. |
| `dataset.py` | `prepare_characters`: đề xuất crop; `review_samples`: duyệt; `load_character_dataset`: chỉ lấy crop đã duyệt đúng tập; `evaluate`: đánh giá cả ảnh. |
| `pipeline.py` | `process`: điều phối; `read_image`: đọc ảnh; `save_result`: lưu JSON/CSV/debug. |

Ví dụ sử dụng từ Python:

```python
from src.ocr import SVMRecognizer
from src.pipeline import PlatePipeline, read_image, save_result

model = SVMRecognizer.load("models/ocr_svm.xml")
pipeline = PlatePipeline(model)
result = pipeline.process(read_image("data/images/0003_07398_b.jpg"))

if result.recognition is not None:
    print(result.recognition.text)
else:
    print(result.status)
save_result(result, "outputs/my_result")
```

## 3. Train SVM từ data như thế nào?

Dữ liệu nguồn gồm **115 ảnh/nhãn, 101 biển khác nhau**. Đã chia theo biển số:
**81 ảnh train / 18 validation / 16 test**. Các ảnh cùng biển ở cùng tập.

SVM phân loại một ký tự, nên cần cắt ký tự từ ảnh toàn cảnh. Prototype đã:

1. Chạy detector/segmentation để tạo crop đề xuất.
2. Bỏ 27 ảnh không có crop đủ số lượng; giữ 88 ảnh để đối chiếu.
3. Xem 12 trang ảnh tại `data/characters/review/`, kiểm tra từng biển và thứ tự crop.
4. Duyệt 775 ký tự: **554 train, 106 validation, 115 test**.
5. Train **chỉ 554 crop train**, 29 lớp, tăng mẫu train thành 3.878 bằng dịch nhẹ/dày/mỏng chữ.
6. Lưu model SVM tuyến tính C=2.5 và thông tin HOG/lớp/nguồn dữ liệu trong metadata.

Crop mờ vẫn có thể khó phân biệt. Lớp hiếm như D/E/N/T/X/Y/Z chỉ có một mẫu train
gốc mỗi lớp; augmentation không thay thế dữ liệu mới.

Các file nguồn/nhãn gốc được giữ nguyên. Chi tiết và quy ước ở [data/README.md](data/README.md).
Model không dùng tên file hoặc nhãn thật khi nhận dạng ảnh.

## 4. Chuẩn bị lại hoặc thêm dữ liệu

Với **bộ data mới**, đặt ảnh/nhãn vào `images/` và `labels/`, sau đó:

```bash
pixi run python -m src audit path/to/new_data
pixi run python -m src split path/to/new_data --output path/to/new_data/splits.json
pixi run python -m src prepare path/to/new_data
```

Mở các ảnh trong `characters/review/`. Chỉ chấp nhận khi từng crop và thứ tự đều
khớp nhãn nguồn. Ví dụ sau khi đã kiểm tra mẫu `0000_05696_b`:

```bash
pixi run python -m src review data --accept 0000_05696_b
pixi run python -m src review data --reject 0000_05696_b
```

Hai dòng trên là hai lựa chọn đối lập; chỉ chạy quyết định mong muốn. `prepare`
không tự đánh dấu verified, và từ chối ghi đè manifest đã có. Với data hiện tại
đã bàn giao crop duyệt, **không cần chạy prepare lại**; dùng `pixi run train`.
Nếu thay ảnh/nhãn/crop, kiểm tra lại bộ chia và duyệt lại dữ liệu. Hàm đọc crop
kiểm tra SHA256 để tránh dùng ảnh đã đổi sau khi duyệt.

Tùy chọn train/đánh giá:

```bash
pixi run python -m src train data --c 2.5 --model models/ocr_svm.xml
pixi run python -m src evaluate data --split validation --output outputs/validation.json
pixi run python -m src evaluate data --split test --output outputs/test.json
pixi run python -m src run data/images/0003_07398_b.jpg --no-model --output outputs/detector_only
```

Chỉ chỉnh tham số bằng train/validation. Tập test dùng để báo cáo, không bổ sung
crop test vào train. Model XML phải luôn đi cùng metadata `.xml.json`.

## 5. GUI

- **Chọn ảnh:** nạp JPG/PNG/BMP và xóa kết quả cũ.
- **Chọn model:** nạp SVM XML cùng metadata.
- **Nhận dạng:** hiện bbox, ảnh biển, chuỗi trước/sau sửa, thời gian và trạng thái.
- **Các bước xử lý:** xem gray, edge, morphology, threshold và từng ký tự.
- **Lưu kết quả:** xuất `result.json`, `result.csv`, ảnh các bước và crop ký tự.
- **Train SVM:** train lại bằng các crop đã duyệt trong data; chạy tiến trình riêng
  để GUI không treo, hiện log và tự nạp model mới khi xong.

Bản đóng gói Linux ở `dist/PlateOCR/` dùng model đi kèm để nhận dạng. Nút Train
SVM trong bản này tắt; muốn train lại, chạy `pixi run train` trong project rồi
`pixi run build`. Có thể kiểm tra model và pipeline trong bản đóng gói bằng:

```bash
dist/PlateOCR/PlateOCR --check-image data/images/0003_07398_b.jpg
```

Các trạng thái: `no_plate`, `no_characters`, `no_model`, `invalid_text`, `ok`.
**`ok` chỉ cho biết chuỗi đúng format**, người dùng vẫn phải đối chiếu với ảnh.

## 6. Kết quả và giới hạn

| Phép đo | Validation | Test |
|---|---:|---:|
| Nhận đúng cả biển trên toàn bộ ảnh | 16/18 = 88,89% | 14/16 = 87,50% |
| CER trên toàn bộ ảnh | 1,27% | 7,04% |
| OCR riêng trên crop đã duyệt | 105/106 = 99,06% | 114/115 = 99,13% |

OCR trên crop là chỉ số của **phần tách được và đã duyệt**, không đại diện cho
mọi ký tự trong toàn bộ ảnh. Chỉ số cả ảnh tính cả những ảnh detector/tách chữ thất bại.
Chưa có bbox ground truth nên chưa công bố độ chính xác detector theo IoU.
`status_counts` chỉ là thống kê trạng thái pipeline, không thay cho độ chính xác detector.
Tập test chỉ 16 ảnh, chưa đủ kết luận tổng quát. Dataset chủ yếu xe máy hai dòng;
biển một dòng/ô tô mới ở mức hỗ trợ code, chưa có đánh giá riêng.

Đây là prototype dùng quy tắc đơn giản, còn lỗi chói, chữ dính/vỡ và biển mờ.
Chi tiết thay đổi và thử nghiệm rút gọn: [REFACTOR.md](REFACTOR.md).
Xem [báo cáo prototype](report/PROTOTYPE.md), [kết quả test](outputs/test.json),
[ảnh GUI](outputs/gui_preview.png). Có 5 kiểm thử cho viền biển, tách ký tự,
dữ liệu và nhận dạng ảnh; GUI đã được kiểm tra offscreen.
