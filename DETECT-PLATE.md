# Phát hiện và nắn biển số

**Câu hỏi:** trong ảnh xe, vùng nào chứa đủ một biển số để tách ký tự?

```text
Ảnh → chuẩn bị → 5 mặt nạ → ứng viên → nắn + segment thử → chọn biển
```

Mã chính: [preprocessing.py](src/preprocessing.py), [detect.py](src/detect.py), [geometry.py](src/geometry.py). Segmentation được giải thích ở [SEGMENT-CHARS.md](SEGMENT-CHARS.md).

## 1. Chuẩn bị ảnh: tạo điều kiện để tìm đúng contour

`prepare_detection_image()` che timestamp theo vùng camera, phóng ảnh **2 lần**, lọc bilateral rồi tăng tương phản CLAHE. Phóng ảnh giúp thao tác trên nét lớn hơn; không khôi phục chi tiết đã mất.

Bilateral lấy trung bình có trọng số theo cả khoảng cách và độ giống mức sáng, giúp giảm nhiễu mà giữ cạnh. CLAHE cân bằng histogram theo từng ô và giới hạn mức khuếch đại, giúp vùng thiếu tương phản rõ hơn.

Hai nhánh dùng ảnh khác nhau:

| Nhánh | Đầu vào | Lý do |
|---|---|---|
| Cạnh | Xám đã bilateral + CLAHE | Làm rõ biến thiên sáng quanh nét chữ |
| Sáng | Xám từ ảnh màu đã resize, trước CLAHE | Giữ ý nghĩa các ngưỡng mức sáng |

![Chuẩn bị ảnh](outputs/current_pipeline/detect_01_preprocess.png)

Vùng timestamp mặc định `(0.55, 0.94, 1, 1)` dành cho dataset camera hiện tại; có thể tắt bằng `timestamp_region=None`. Ảnh nguồn được giữ nguyên để nắn biển sau này.

## 2. Năm mặt nạ: giữ nhiều giả thuyết

Một ngưỡng sáng có thể nối nền biển với dè xe. `make_masks()` tạo **năm nguồn ứng viên độc lập**:

| Nguồn | Thuật toán | Closing, rộng × cao |
|---|---|---|
| Cạnh | Sobel X → Otsu | 17 × 7 |
| Sáng | Otsu, 120, 160, 200 | 5 × 5 |

Sobel X làm rõ **biên dọc**, thường xuất hiện ở các nét chữ. Otsu tự chọn ngưỡng để tách hai nhóm mức sáng; các ngưỡng cố định bổ sung những trường hợp Otsu cắt chưa sát.

Otsu chọn $t$ làm hai nhóm cách nhau rõ nhất:

$$
t^*=\arg\max_t\;\omega_0(t)\omega_1(t)[\mu_0(t)-\mu_1(t)]^2,
$$

với $\omega$ là tỷ lệ pixel và $\mu$ là mức xám trung bình của mỗi nhóm.

Closing là giãn rồi co với cùng kernel:

$$
A\bullet B=(A\oplus B)\ominus B.
$$

Nó nối các vùng đủ gần để contour bao được cụm ký tự. Kernel rộng ưu tiên nối theo chiều ngang. Tìm contour **riêng từng mask**, sau đó mới gom ứng viên.

![Năm mặt nạ](outputs/current_pipeline/detect_02_masks.png)

## 3. Lọc và xếp hạng ứng viên

`find_candidates()` lấy contour, khung xoay `minAreaRect` và bbox. Các tiêu chí hiện tại:

| Đại lượng | Điều kiện |
|---|---|
| Cạnh ngắn của khung xoay | ≥ 10 pixel trên ảnh xử lý |
| Diện tích khung xoay / diện tích ảnh | 0.002–0.15 |
| Tỷ lệ rộng/cao của bbox contour | 0.65–6 |
| Extent: diện tích contour / diện tích khung xoay | ≥ 0.4 |
| Độ bão hòa HSV trung bình | ≤ 110 |
| Mật độ pixel Canny trong bbox | 0.035–0.5 |

Sobel tạo mask; **Canny 70/180 đo mật độ cạnh** để đánh giá ứng viên. Các thành phần tối trong bbox được đếm sơ bộ nếu có kích thước giống chữ.

Với $n$ là số thành phần đó, $e$ là extent, $d$ là mật độ cạnh và $s$ là độ bão hòa trung bình:

$$
S=2\frac{\min(n,10)}{10}+e+\min(d/0.15,1)+(1-s/255).
$$

Điểm này dùng xếp hạng, không phải xác suất. Sau khi sắp điểm giảm dần, bỏ bbox gần trùng theo:

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}>0.8.
$$

![Ứng viên và điểm](outputs/current_pipeline/detect_03_candidates.png)

## 4. Quyết định bằng bố cục ký tự

`choose_candidate()` kiểm tra tối đa **20 ứng viên**. Mỗi vùng được nắn và segment thật:

| Biển đang xử lý | Bố cục chấp nhận |
|---|---|
| Hai dòng | Trên 3–4 ký tự; dưới 4–5 |
| Một dòng | 7–9 ký tự |

Vùng sai bố cục bị loại. Với biển hai dòng, hàng trên có bốn ký tự được cộng 2 điểm. Chọn vùng hợp lệ có tổng điểm lớn nhất, **không đọc nhãn TXT để chọn vùng**.

![Đối chiếu ứng viên](outputs/current_pipeline/detect_04_layout.png)

Đây là bước tránh lấy cả biển và dè xe: một bbox sáng lớn có thể qua lọc hình học nhưng không tạo được hai hàng chữ hợp lý.

## 5. Đổi tọa độ và nắn ảnh

Các góc ứng viên đang ở ảnh phóng lớn. Trước khi cắt ảnh nguồn:

$$
x_o=x_p/s_x,\qquad y_o=y_p/s_y.
$$

`order_corners()` sắp **trên-trái → trên-phải → dưới-phải → dưới-trái**. `rectify_plate()` ánh xạ bốn góc vào hình chữ nhật bằng homography:

$$
\lambda\begin{bmatrix}u\\v\\1\end{bmatrix}
=H\begin{bmatrix}x\\y\\1\end{bmatrix}.
$$

Khung có rộng/cao > 2.2 được đưa về rộng **320**; còn lại **200**. Chiều cao giữ tỷ lệ, tối thiểu 32 pixel. `warpPerspective` dùng nội suy cubic.

![Đổi tọa độ và nắn](outputs/current_pipeline/detect_05_geometry.png)

Bốn góc lấy từ khung chữ nhật xoay: chủ yếu chỉnh nghiêng và chuẩn hóa kích thước, chưa phải tìm chính xác tứ giác biển bị phối cảnh mạnh.

## 6. Đầu ra và cách nối pipeline

```python
color, gray, scales, debug = prepare_detection_image(image)
masks, mask_debug = make_masks(color, gray)
candidates = find_candidates(masks, color, gray)
chosen = choose_candidate(candidates, image, scales, line_count=2)
```

`detect_plate()` trả `plate`, `bbox`, `score`, `segmentation`, `debug`. **BBox cuối ở ảnh nguồn**; bbox trong hình ứng viên ở ảnh phóng lớn. Pipeline và bước tạo dataset dùng lại `segmentation`, không tách lần hai.

Ví dụ `0002_02554_b`: 4 ứng viên sau lọc; chọn `bright_160`; bbox `(203, 143, 92, 82)`; ảnh nắn rộng × cao **200 × 174**.

![Ba kết quả thực tế](outputs/current_pipeline/detect_06_examples.png)

**Tư duy cốt lõi:** dùng mask để đề xuất vùng, dùng nội dung và bố cục chữ để quyết định. Nếu không có vùng hợp lệ, trả `plate=None` thay vì đưa vùng nhiễu vào OCR.

## Chạy lại hình và số liệu

```bash
pixi run python -B experiments/update_pipeline_docs.py
```

Ảnh và [số liệu](outputs/current_pipeline/measurements.json) được đo từ source hiện tại; ngưỡng là cấu hình prototype, không bảo đảm tối ưu cho mọi camera. [Bảng ứng viên](outputs/current_pipeline/candidate_layouts.csv). Tham khảo: [OpenCV morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html), [biến đổi hình học](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).
