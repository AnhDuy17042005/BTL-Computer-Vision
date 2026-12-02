# Dữ liệu OCR SVM của prototype

## Dữ liệu gốc

- `images/`: 115 ảnh JPG 472×303; `labels/`: 115 TXT cùng tên, nhãn chuỗi cả biển.
- 101 biển khác nhau, ảnh cùng biển giữ trong cùng tập.
- `cleanup_report.json`: lịch sử sửa nhãn trước đây; đường dẫn cách ly là lịch sử.
- `splits.json`: seed 42, train/validation/test có 81/18/16 ảnh, 71/15/15 biển.
- Dữ liệu gốc được giữ nguyên khi tạo crop/train. Audit chỉ kiểm tra cấu trúc/format,
  không chứng minh chữ trên ảnh đúng nhãn.

## Bộ ký tự đã chuẩn bị

```text
characters/
├── manifest.csv          # Crop, nhãn, sample_id, dòng, thứ tự, split, verified, SHA256
├── preparation.json      # 88 ảnh đề xuất, 27 ảnh bỏ qua khi tạo crop và lý do
├── review_log.json       # Các mẫu đã xem và chấp nhận
├── review/               # 12 trang đối chiếu biển và crop với nhãn
├── train/<ký tự>/*.png
├── validation/<ký tự>/*.png
└── test/<ký tự>/*.png
```

Đã xem tất cả 12 trang đối chiếu. 775 crop được duyệt: **554 train từ 63 ảnh,
106 validation từ 12 ảnh, 115 test từ 13 ảnh**. Một số crop còn mờ/đứt nét;
nhãn được đối chiếu bằng ảnh biển và thứ tự đọc. Các lớp hiếm ít mẫu là hạn chế.
Khớp số ký tự chỉ giúp đề xuất, không tự coi là xác minh.

Mỗi PNG là nhị phân chữ trắng nền đen, shape `(48,32)`, giữ tỷ lệ và padding.
Tên file `<sample_id>_<line>_<index>.png`; line/index bắt đầu từ 0.
Header manifest:

```csv
crop_path,sample_id,label,line,index,split,verified,sha256
```

- `crop_path` tương đối với data/, nhãn một ký tự A–Z/0–9.
- `sample_id` phải thuộc dữ liệu gốc; split phải khớp splits.json.
- Chỉ `verified=true` mới được đọc để train/đánh giá ký tự.
- SHA256 kiểm tra crop chưa bị sửa sau khi duyệt; model metadata lưu hash manifest/splits.
- Augmentation chỉ sinh trong RAM khi train, không trộn crop giữa các tập.

## Các lệnh

```bash
pixi run audit
pixi run train
pixi run python -m src review data --reject 059
```

Dòng reject minh họa cách thu hồi duyệt một mẫu, chỉ chạy nếu bạn đã xem và muốn
loại mẫu đó. Train luôn đọc lại manifest hiện hành, không tự đưa mẫu bị loại vào.
Với bộ đã chuẩn bị, lệnh prepare từ chối ghi đè. Với bộ mới: audit → split →
prepare → xem review → review --accept các sample_id đã xác minh → train.

Nếu sửa nhãn gốc/thêm ảnh, cần nhóm thống nhất bộ chia mới. Nếu sửa crop, cần
cập nhật manifest/hash sau khi đối chiếu lại, không giữ trạng thái duyệt cũ.

## Đánh giá

Chỉ số ký tự trên crop đã duyệt là đánh giá OCR riêng của phần tách được.
Đánh giá cả ảnh vẫn dùng TẤT CẢ 18 ảnh validation và 16 ảnh test, gồm cả ảnh tạo
crop thất bại. Không dùng nhãn thật để chọn ứng viên trong lúc nhận dạng.

Chưa có bbox ground truth nên không công bố độ chính xác định vị biển.
`status_counts` chỉ thống kê tiến độ xử lý, không thay thế đánh giá bbox.
