# Kết quả prototype HOG + SVM

## Thiết lập

- Detector OpenCV cổ điển: ngưỡng sáng/cạnh, contour, lọc hình học và bố cục chữ.
- Segmentation adaptive threshold + projection + connected components.
- OCR HOG 32×48 + OpenCV SVM tuyến tính C=2.5, augmentation chỉ trên train.
- 115 ảnh / 101 biển, chia theo biển seed 42: 81 train, 18 validation, 16 test.
- 554 crop train đã duyệt, 29 lớp, 3.878 mẫu sau augmentation; không dùng test để train.
- Detector/segmentation được điều chỉnh trên train/validation. C=2.5 là baseline cố định;
  validation dùng đo kết quả. Không chọn model theo kết quả test.

## Kết quả

| Chỉ số | Validation | Test |
|---|---:|---:|
| Exact-match cả biển | 16/18 = 88.89% | 14/16 = 87.50% |
| CER cả ảnh | 1.27% | 7.04% |
| OCR trên crop đã duyệt | 99.06% / 106 crop | 99.13% / 115 crop |
| Thời gian trung bình lần chạy này | 22.0 ms/ảnh | 22.3 ms/ảnh |

Chỉ số OCR trên crop chỉ đánh giá phần đã tách và xác minh, có thiên lệch về ảnh
xử lý được. Exact-match/CER toàn pipeline tính mọi ảnh trong tập, kể cả no_plate.
Chưa có bbox chuẩn nên không đo độ chính xác định vị. `status_counts` chỉ là
thống kê trạng thái pipeline. Thời gian phụ thuộc máy/môi trường.

## Các lỗi trên test

| Mẫu | Nhãn thật | Dự đoán | Trạng thái |
|---|---|---|---|
| 0014_02176_b | 52U44702 | 62U44702 | ok |
| 0020_07156_b | 59N169575 | — | no_plate |

Một ảnh chưa có ứng viên đáp ứng quy tắc bố cục; một ảnh nhầm 5 thành 6 do nét
ký tự bị mất. `ok` vẫn có thể sai so với nhãn thật. Validation còn hai lỗi:
`0011_00515_b` tách thừa nét, `0049_04676_b` nhầm một ký tự OCR.
Chi tiết cải thiện và các phép thử rút gọn ở `REFACTOR.md`.

## Giới hạn và kiểm chứng

- Test chỉ 16 ảnh, cùng bối cảnh camera bãi xe, chủ yếu xe máy hai dòng.
- Các chữ D/E/N/T/X/Y/Z chỉ có một crop train gốc mỗi lớp; cần dữ liệu đa dạng hơn.
- Chưa kiểm chứng riêng biển một dòng/ô tô, cảnh đêm hoặc nhiều xe.
- Crop gốc không thay đổi sau khi duyệt; metadata model chứa hash manifest và splits.
- Kiểm thử: 5 unit/integration tests; GUI offscreen đã chạy train QProcess,
  nạp lại model, nhận dạng ảnh và chụp preview. Bản đóng gói Linux đã khởi động
  và nhận dạng đúng ảnh mẫu bằng model kèm theo. Cần thử chuột trên desktop thực tế.

## Artifact

- Model: `models/ocr_svm.xml`, `models/ocr_svm.xml.json`.
- Train report: `outputs/training_report.json`.
- Chi tiết: `outputs/validation.json`, `outputs/test.json`.
- Demo: `outputs/demo/`, `outputs/gui_preview.png`.
- Dữ liệu/ảnh duyệt: `data/characters/`.
- Bản GUI Linux: `dist/PlateOCR/`, tạo lại bằng `pixi run build`.
