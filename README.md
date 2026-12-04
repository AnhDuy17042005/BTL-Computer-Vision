# Nhận dạng biển số — HOG + SVM

Đồ án ME4201 – HK261: nhận dạng biển số từ **ảnh tĩnh** bằng xử lý ảnh cổ điển, đặc trưng HOG và SVM tuyến tính. Giao diện PySide6 hỗ trợ chọn model, nhận dạng và xem các bước xử lý. Dataset hiện tại chủ yếu là biển xe máy hai dòng.

## Chạy dự án

Yêu cầu **Pixi**; môi trường trong `pixi.toml` hỗ trợ Linux 64-bit. Chạy tại thư mục gốc:

```bash
# Cài môi trường
pixi install --locked

# Tạo dataset ký tự từ ảnh và nhãn
pixi run prepare-data

# Train SVM, đánh giá trên validation và lưu model XML
pixi run train

# Mở giao diện nhận dạng
pixi run gui
```

Nếu đã có model, chỉ cần cài môi trường và chạy GUI.

**Trong GUI:** Chọn model `.xml` → Chọn ảnh → Chọn số dòng → Nhận dạng. Tab **Các bước xử lý** hiển thị ảnh trung gian; nút **Lưu kết quả** xuất kết quả và ảnh. Huấn luyện chạy riêng bằng terminal.

Muốn đổi C và đánh giá thêm trên crop test:

```bash
pixi run python -m src.train --c 1.0 --test
```

Model mặc định được lưu theo thời gian: `models/SVM-OCR-YYYY-MM-DD_HH-MM-SS.xml`, gồm cả SVM và metadata cấu hình HOG/alphabet.

## Dữ liệu

```text
data/
├── images/                  # Ảnh xe: ten_anh.jpg
├── labels/                  # Nhãn cùng tên: ten_anh.txt
└── characters/              # Sinh bởi prepare-data
    ├── train/5/ten_anh_00.png
    ├── validation/...
    └── test/...
```

TXT chứa chuỗi biển liền nhau, ví dụ `59H133046`. Ảnh cùng biển được chia vào cùng tập train/validation/test; crop được lưu theo nhãn ký tự. Khi tạo lại dataset, dùng thư mục `data/characters/` trống để tránh lẫn crop cũ.

## Flow hoạt động

**Chuẩn bị dữ liệu và huấn luyện:**

```text
Ảnh + TXT → chia tập theo biển → detect/segment → crop ký tự + nhãn
         → augmentation chỉ tập train → HOG 540 chiều → train SVM → XML
```

**Nhận dạng:**

```text
Ảnh xe → tiền xử lý → mask cạnh/vùng sáng → ứng viên biển
       → nắn và segment thử → chọn vùng có bố cục hợp lệ
       → ký tự 32×48 → HOG → SVM → ghép chuỗi → hiển thị
```

Pipeline dùng lại kết quả segmentation từ detector. GUI thêm gạch ngang, dấu chấm và xuống dòng để dễ đối chiếu; chuỗi OCR gốc được giữ nguyên.

## Cấu trúc dự án

```text
src/
├── dataset.py             # Đọc ảnh và nhãn nguồn
├── split_dataset.py       # Chia tập theo nhóm biển
├── character_dataset.py   # Tạo và đọc dataset ký tự
├── preprocessing.py       # Tiền xử lý, tạo mask
├── detect.py              # Tìm và chọn vùng biển
├── geometry.py            # Sắp góc, nắn biển
├── segment.py             # Tách dòng, tách và chuẩn hóa chữ
├── augmentation.py        # Dịch nhẹ, làm dày/mỏng nét chữ
├── features.py            # HOG và mã hóa nhãn
├── svm.py                 # Train, predict, lưu/nạp SVM
├── train.py               # Chương trình huấn luyện
├── ocr.py                 # Nhận dạng ký tự bằng model
└── pipeline.py            # Điều phối nhận dạng toàn ảnh
gui/main.py                # Giao diện PySide6
models/                    # Model XML
experiments/               # Script minh họa và so sánh thuật toán
outputs/                   # Hình và số liệu thực nghiệm
pixi.toml                  # Môi trường và lệnh chạy
```

## Một số kết quả

**Phát hiện và nắn vùng biển:**

![Kết quả phát hiện biển trên ba ảnh](outputs/current_pipeline/detect_06_examples.png)

**Lọc thành phần liên thông để lấy ký tự:**

![Các thành phần trước và sau lọc](outputs/current_pipeline/segment_04_components.png)

**Nhận dạng và trình bày kết quả:**

![Kết quả nhận dạng HOG và SVM](outputs/current_pipeline/hog_08_inference.png)

## Tài liệu thuật toán

- [DETECT-PLATE.md](DETECT-PLATE.md): mask, chọn ứng viên và nắn biển.
- [SEGMENT-CHARS.md](SEGMENT-CHARS.md): loại viền, chia dòng và tách ký tự.
- [HOG-SVM.md](HOG-SVM.md): augmentation, HOG, SVM và đánh giá.
