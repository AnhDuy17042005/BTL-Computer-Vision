"""Nội dung tài liệu ngắn, điền số liệu do update_pipeline_docs.py đo được."""

import json
from pathlib import Path
import re


def md_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(str(value) for value in row) + " |" for row in rows],
    ])


DETECT = r"""# Phát hiện và nắn biển số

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

Ví dụ `0002_02554_b`: @@CANDIDATES@@ ứng viên sau lọc; chọn `@@CHOSEN_SOURCE@@`; bbox `@@BBOX@@`; ảnh nắn rộng × cao **@@PLATE_WH@@**.

![Ba kết quả thực tế](outputs/current_pipeline/detect_06_examples.png)

**Tư duy cốt lõi:** dùng mask để đề xuất vùng, dùng nội dung và bố cục chữ để quyết định. Nếu không có vùng hợp lệ, trả `plate=None` thay vì đưa vùng nhiễu vào OCR.

## Chạy lại hình và số liệu

```bash
pixi run python -B experiments/update_pipeline_docs.py
```

Ảnh và [số liệu](outputs/current_pipeline/measurements.json) được đo từ source hiện tại; ngưỡng là cấu hình prototype, không bảo đảm tối ưu cho mọi camera. [Bảng ứng viên](outputs/current_pipeline/candidate_layouts.csv). Tham khảo: [OpenCV morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html), [biến đổi hình học](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).
"""


SEGMENT = r"""# Tách và chuẩn hóa ký tự

**Câu hỏi:** trong ảnh biển đã nắn, đâu là các ký tự và thứ tự đọc của chúng?

```text
Biển → nhị phân → loại viền → chia dòng → thành phần liên thông → crop → 32×48
```

Mã chính: [segment.py](src/segment.py). Đầu vào lấy từ [detector](DETECT-PLATE.md); đầu ra dùng cho [HOG + SVM](HOG-SVM.md).

## 1. Nhị phân hóa: đưa chữ tối thành foreground trắng

`threshold_plate()` chuyển xám, Gaussian 3×3 rồi adaptive Gaussian threshold đảo. Ngưỡng thay đổi theo vùng lân cận **21×21**:

$$
T(x,y)=\mu_G(x,y)-7.
$$

$\mu_G$ là trung bình có trọng số Gaussian của vùng lân cận. Pixel đủ tối so với ngưỡng thành trắng; nền sáng thành đen. Cách này thích ứng với độ sáng không đều trên biển.

![Nhị phân hóa](outputs/current_pipeline/segment_01_threshold.png)

Ảnh nhị phân chỉ phân biệt foreground/background; chưa biết vùng trắng nào là chữ hay viền.

## 2. Loại viền trước khi chia dòng

`clear_outer_border()` xóa dải mép:

$$
m=\max\left(2,\operatorname{round}(0.025\min(H,W))\right).
$$

Sau đó `remove_border_components()` xóa **toàn bộ thành phần liên thông chạm ranh giới vùng trong**. Chỉ xóa vài hàng/cột là chưa đủ: phần viền còn sót có thể giống chữ `1` và làm lệch biểu đồ chia dòng.

![Loại viền](outputs/current_pipeline/segment_02_border.png)

Ví dụ đang dùng: mép rộng **@@MARGIN@@ pixel**; loại thêm **@@REMOVED_PIXELS@@ pixel foreground** theo thành phần. Nếu chữ dính vào viền, bước này có thể làm mất chữ; ảnh `plate_border_removed` giúp nhìn thấy điều đó.

## 3. Chia hai dòng bằng horizontal projection

Đếm pixel trắng trên từng hàng:

$$
P(y)=\sum_x\mathbf{1}[B(x,y)>0],\qquad
\bar P(y)=\frac15\sum_{k=-2}^{2}P(y+k).
$$

Chọn hàng có giá trị nhỏ nhất trong vùng giữa ảnh:

$$
y^*=\arg\min_{0.35H\le y<0.65H}\bar P(y).
$$

Hàng ít nét thường là khoảng trống giữa hai dòng. Chỉ tìm vùng giữa để tránh chọn lề trên/dưới. Biển một dòng giữ toàn bộ chiều cao.

![Projection và đường chia](outputs/current_pipeline/segment_03_projection.png)

Ở ảnh minh họa, đường chia là **y=@@CUT@@**, tạo các khoảng hàng `@@REGIONS@@`. Vùng biển phải được cắt đúng trước bước này; projection không sửa được bbox chứa cả dè xe.

## 4. Connected components: tìm vùng chữ và loại nhiễu

`extract_characters()` gán nhãn foreground với **liên thông 8**, rồi lọc từng vùng trong mỗi dòng:

| Thuộc tính vùng | Điều kiện |
|---|---|
| Chiều cao $h$ | ≥ 0.4 chiều cao dòng |
| Chiều rộng $w$ | Từ `max(3, 0.025W)` đến `0.3W` |
| Diện tích pixel | ≥ 12 |
| Tỷ lệ $h/w$ | ≥ 0.9 |
| Dải viền hẹp sát cạnh | Loại nếu nằm trong vùng cạnh 5% và rộng < 4% ảnh |

Ở đây $W$ là chiều rộng ảnh biển. Các điều kiện giảm chấm, gạch ngang, mảnh nhỏ và viền; chúng là quy tắc hình học, chưa phải nhận dạng chữ.

![Thành phần liên thông và các vùng giữ lại](outputs/current_pipeline/segment_04_components.png)

Mỗi crop chỉ lấy pixel có đúng nhãn thành phần, tránh mang vùng nhiễu khác trong cùng bbox:

```python
mask = labels[y:y+h, x:x+w] == component_id
crop = np.where(mask, 255, 0).astype(np.uint8)
```

Bbox dòng được đổi về ảnh biển bằng `y_plate = y_local + start`. Tọa độ này chưa phải tọa độ ảnh xe.

## 5. Chuẩn hóa: giữ tỷ lệ và căn giữa

`normalize_character()` cắt sát foreground, dành padding 2 pixel trên canvas rộng 32, cao 48. Với crop rộng $w$, cao $h$:

$$
s=\min(28/w,44/h),\qquad
w'=\operatorname{round}(sw),\quad h'=\operatorname{round}(sh).
$$

Resize nearest-neighbor, rồi đặt ở:

$$
left=\lfloor(32-w')/2\rfloor,\qquad
top=\lfloor(48-h')/2\rfloor.
$$

![Crop trước và sau chuẩn hóa](outputs/current_pipeline/segment_05_normalization.png)

Giữ tỷ lệ giúp chữ `1` không bị kéo ngang như chữ `0`. Mọi ảnh đầu ra có **shape `(48,32)`, kiểu `uint8`**, chữ trắng trên nền đen. Chuẩn hóa không sửa được crop thiếu nét hoặc chứa viền.

## 6. Thứ tự đọc và dữ liệu trả về

Trong mỗi dòng, sắp theo x tăng dần; ghép dòng trên trước, dòng dưới sau. Ảnh minh họa giữ **@@LINE_COUNTS@@** ký tự theo dòng.

![Thứ tự đọc](outputs/current_pipeline/segment_06_reading_order.png)

Mỗi phần tử trong `characters` giữ:

| Trường | Nội dung |
|---|---|
| `image` | Ảnh chuẩn 32×48 đưa vào HOG |
| `raw_image` | Crop trước chuẩn hóa |
| `bbox` | Vị trí trên ảnh biển đã nắn |
| `line`, `index` | Dòng và vị trí trong dòng, bắt đầu từ 0 |

Detector dùng kết quả này để chọn ứng viên; pipeline dùng lại để OCR. Chỉ sau OCR mới có thêm `label` dự đoán.

**Tư duy cốt lõi:** tách chữ dựa trên foreground, hình học và thứ tự không gian. Đủ chín crop chưa chứng minh chín crop đều đúng; cần nhìn ảnh trung gian.

## Chạy lại hình và số liệu

```bash
pixi run python -B experiments/update_pipeline_docs.py
```

Ví dụ: `0002_02554_b.jpg`, biển sau nắn **@@PLATE_WH@@**. [Số liệu hiện tại](outputs/current_pipeline/measurements.json). Tham khảo: [OpenCV threshold](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html), [connected components](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).
"""


HOG = r"""# HOG + SVM: từ ảnh ký tự đến văn bản

**Câu hỏi:** biến hình dạng chữ thành số như thế nào để học và dự đoán lớp ký tự?

```text
TRAIN: crop + nhãn → augmentation → HOG (X), mã nhãn (y) → SVM → XML
ĐỌC:   ảnh xe → detect/segment → HOG → SVM → giải mã → chuỗi biển
```

Mã chính: [features.py](src/features.py), [augmentation.py](src/augmentation.py), [svm.py](src/svm.py), [train.py](src/train.py), [ocr.py](src/ocr.py). Phần trước: [detect](DETECT-PLATE.md), [segment](SEGMENT-CHARS.md).

## 1. Dataset: chia trước, tách ký tự sau

`split_dataset()` gom ảnh theo chuỗi biển số, trộn với seed 42 rồi chia gần **70/15/15 theo nhóm biển**. Các ảnh cùng biển nằm trong cùng tập.

`character_dataset.py` detect/segment từng ảnh, ghép crop với nhãn theo thứ tự đọc khi số lượng khớp, rồi lưu PNG trong thư mục mang tên nhãn.

```text
data/characters/train/5/ten_anh_00.png → nhãn "5"
```

![Phân chia dữ liệu](outputs/current_pipeline/hog_01_dataset.png)

@@DATASET_TABLE@@

Nhãn ghép tự động vẫn cần xem lại; đủ số crop không bảo đảm đúng hình chữ. Dùng output trống khi tạo lại dataset để tránh lẫn crop cũ.

## 2. Augmentation: thay vị trí và độ dày, giữ nhãn

`augment_character()` tạo tối đa **bảy** mẫu: gốc, bốn bản dịch 1 pixel, dilation 2×2 và erosion 2×2. Ảnh mất hết nét được bỏ.

$$
\begin{bmatrix}x'\\y'\end{bmatrix}
=\begin{bmatrix}1&0&d_x\\0&1&d_y\end{bmatrix}
\begin{bmatrix}x\\y\\1\end{bmatrix}.
$$

![Bảy biến thể cùng nhãn](outputs/current_pipeline/hog_02_augmentation.png)

Chỉ tăng mẫu **train**, sau khi chia tập. Lặp nhãn theo số biến thể. Không căn giữa lại sau phép dịch; như vậy sẽ triệt tiêu biến đổi vừa tạo.

```python
train_images, train_labels = augment_training_data(train_images, train_labels)
X_train, y_train = prepare_training_data(train_images, train_labels)
model = train_svm(X_train, y_train, c=args.c)
```

Dataset hiện có **@@TRAIN_CROPS@@ crop train**, tạo **@@AUGMENTED@@ mẫu** trong bộ nhớ. Augmentation không tạo ra lớp chữ chưa có trong dữ liệu nguồn.

## 3. HOG: mô tả hướng nét theo vị trí

HOG tính gradient bên trong từ ảnh ký tự, rồi gom phiếu hướng theo cell:

$$
m=\sqrt{G_x^2+G_y^2},\qquad
\theta=\operatorname{atan2}(G_y,G_x)\bmod180^\circ.
$$

Pixel có biên mạnh bỏ phiếu lớn hơn; hướng được phân bổ vào các bin lân cận. Hướng gradient gần vuông góc nét chữ tại biên, không phải hướng chạy dọc nét.

| Cấu hình hiện tại | Giá trị |
|---|---|
| Cửa sổ ảnh, rộng × cao | 32 × 48 |
| Cell / block / stride | 8×8 / 16×16 / 8×8 |
| Hướng | Unsigned, 9 bin |
| Gamma correction | **@@GAMMA@@** |

![Từ gradient tới HOG](outputs/current_pipeline/hog_03_descriptor.png)

Ảnh có 3×5 vị trí block. Mỗi block có 2×2 cell × 9 bin:

$$
D=3\cdot5\cdot2\cdot2\cdot9=540.
$$

HOG giữ thông tin hướng **và vị trí**. Một histogram toàn ảnh chỉ giúp nhìn phân bố hướng, chưa phải vector HOG cuối. HOG không học từ nhãn; SVM mới học.

## 4. L2-Hys: giảm phụ thuộc vào tương phản

Các block chồng lấp được chuẩn hóa cục bộ. Ý tưởng L2-Hys:

$$
u=\frac{h}{\|h\|_2+\varepsilon_1},\quad
v=\min(u,0.2),\quad
\widehat h=\frac{v}{\|v\|_2+\varepsilon_2}.
$$

![Các bước chuẩn hóa một block](outputs/current_pipeline/hog_04_normalization.png)

Ngưỡng 0.2 áp dụng ở bước giữa; chuẩn hóa lại có thể tạo hệ số cuối >0.2. Script vẽ đã đối chiếu các block với `HOG.compute()`; công thức trên diễn giải quy trình, không mô tả mọi chi tiết cộng phiếu của thư viện.

## 5. Ma trận đặc trưng và mã nhãn

`extract_features()` xếp mỗi vector thành một hàng. `encode_labels()` dùng bảng cố định `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ`: ví dụ `V → 31`.

$$
X\in\mathbb{R}^{N\times540},\qquad y\in\mathbb{Z}^{N}.
$$

![Ma trận ví dụ sau augmentation](outputs/current_pipeline/hog_05_matrix.png)

`X` là float32, `y` là int32; hàng i và nhãn i phải cùng một ảnh. Mã lớp là tên số hóa, không có ý nghĩa khoảng cách. Ma trận train hiện tại có shape **`@@TRAIN_SHAPE@@`**; hình chỉ dùng chín crop để dễ nhìn.

## 6. SVM: học biên phân loại trong không gian HOG

Với hai lớp lý thuyết $t_i\in\{-1,+1\}$:

$$
f(x)=w^Tx+b,\qquad \text{độ rộng margin}=2/\|w\|_2.
$$

Soft margin cân bằng biên rộng và mức vi phạm:

$$
\min_{w,b}\frac12\|w\|_2^2
+C\sum_i\max(0,1-t_i f(x_i)).
$$

![SVM và hinge loss](outputs/current_pipeline/hog_06_svm.png)

Hình dùng **dữ liệu 2D tổng hợp** để nhìn margin; model OCR vẫn học 540 chiều. C lớn tăng mức phạt vi phạm margin, không bảo đảm tăng accuracy trên ảnh mới.

C-SVC nhiều lớp dùng one-vs-one. Model đang xét học **@@CLASSES@@ lớp**, tương ứng **@@PAIRS@@ cặp phân biệt**; dự đoán là lớp thắng phiếu, không phải xác suất.

**C thực tế của XML là @@C@@.** `train.py` mặc định truyền `--c=1`; giá trị mặc định 2.5 trong `svm.py` chỉ áp dụng khi gọi hàm mà không truyền C. Bảng alphabet có 36 mã không có nghĩa mọi model đều học đủ 36 lớp.

## 7. Đánh giá crop và đánh giá toàn biển là hai việc khác nhau

$$
A_{char}=\frac{\text{số crop dự đoán đúng}}{\text{tổng crop}},\qquad
A_{plate}=\frac{\text{số ảnh có chuỗi khớp hoàn toàn}}{\text{tổng ảnh nguồn}}.
$$

![Hai loại accuracy](outputs/current_pipeline/hog_07_evaluation.png)

@@METRICS_TABLE@@

Crop accuracy ở đây đo trên **crop gốc đang lưu**, không phải tập train tăng cường. Đánh giá toàn biển tính cả ảnh detect thất bại. Test chỉ có 16 ảnh và đã được xem trong quá trình phát triển; đây là đối chiếu thực nghiệm hiện tại, không phải benchmark độc lập lớn.

## 8. Lưu model và nhận dạng

`save_svm()` lưu SVM và metadata HOG/alphabet trong cùng XML. `load_ocr_model()` kiểm tra cấu hình trước khi dùng. Model được nạp một lần; mỗi ảnh mới chạy detect/segment rồi:

```python
X = extract_features(images)
class_ids = predict_svm(model, X)
text = "".join(ID_TO_CHAR[int(i)] for i in class_ids)
```

![Nhận dạng và trình bày](outputs/current_pipeline/hog_08_inference.png)

`pipeline.py` dùng lại segmentation từ detector. GUI thêm gạch ngang, dấu chấm và xuống dòng theo `line`; **chuỗi OCR gốc vẫn giữ nguyên** để so với nhãn.

**Tư duy cốt lõi:** crop sạch → biểu diễn nhất quán → đủ dữ liệu có nhãn → học biên → đánh giá trên ảnh nguồn. Augmentation hoặc đổi C không thay thế việc lấy đúng vùng biển.

## Chạy lại và nguồn số liệu

Model minh họa: [@@MODEL_NAME@@](@@MODEL_PATH@@), **@@CLASSES@@ lớp, @@MODEL_TRAIN_ROWS@@ mẫu train theo metadata**.

```bash
pixi run python -B experiments/update_pipeline_docs.py
```

Lệnh chỉ cập nhật tài liệu/ảnh, không train hoặc sửa model. [Số liệu và cấu hình](outputs/current_pipeline/measurements.json), [dự đoán từng ảnh](outputs/current_pipeline/plate_predictions.csv). Tham khảo: [HOGDescriptor](https://docs.opencv.org/5.0/main_modules/classcv_1_1HOGDescriptor.html), [OpenCV SVM](https://docs.opencv.org/4.x/d1/d2d/classcv_1_1ml_1_1SVM.html).
"""


def write_documents(repo, output, report):
    detector = report["detector"]
    seg = report["segmentation"]
    summary = report["summary"]
    classes = len(report["model_metadata"]["trained_characters"])
    values = {
        "CANDIDATES": detector["candidates"],
        "CHOSEN_SOURCE": detector["chosen_source"],
        "BBOX": str(tuple(detector["bbox"])),
        "PLATE_WH": f"{detector['plate_shape'][1]} × {detector['plate_shape'][0]}",
        "MARGIN": seg["margin"], "REMOVED_PIXELS": seg["removed_pixels"],
        "CUT": seg["cut"], "REGIONS": str(seg["regions"]),
        "LINE_COUNTS": " + ".join(map(str, seg["counts"])),
        "TRAIN_CROPS": summary["train"]["original_crops"],
        "AUGMENTED": report["augmented_train_samples"],
        "TRAIN_SHAPE": str(tuple(report["augmented_X_shape"])),
        "GAMMA": "Bật" if report["hog_config"]["gamma_correction"] else "Tắt",
        "CLASSES": classes, "PAIRS": classes * (classes - 1) // 2,
        "C": f"{report['model_C']:g}",
        "MODEL_NAME": Path(report["model"]).name, "MODEL_PATH": report["model"],
        "MODEL_TRAIN_ROWS": report["model_metadata"]["train_samples"],
        "DATASET_TABLE": md_table(["Tập", "Nhóm biển", "Ảnh nguồn", "Crop gốc"],
            [(name, data["groups"], data["source_images"], data["original_crops"]) for name, data in summary.items()]),
        "METRICS_TABLE": md_table(["Tập", "Đúng crop / tổng", "Đúng toàn biển / tổng"],
            [(name, f"{data['crop_correct']}/{data['original_crops']} ({data['crop_accuracy']:.1%})",
              f"{data['plate_correct']}/{data['source_images']} ({data['plate_accuracy']:.1%})")
             for name, data in summary.items()]),
    }
    templates = {"DETECT-PLATE.md": DETECT, "SEGMENT-CHARS.md": SEGMENT, "HOG-SVM.md": HOG}
    changes = {}
    for name, template in templates.items():
        path = repo / name
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        content = re.sub(r"@@([A-Z_]+)@@", lambda match: str(values[match.group(1)]), template).strip() + "\n"
        assert "@@" not in content
        assert content.count("```") % 2 == 0
        assert sum(line.strip() == "$$" for line in content.splitlines()) % 2 == 0
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", content):
            if not target.startswith(("http://", "https://", "#")):
                assert (repo / target.split("#")[0]).exists(), (name, target)
        path.write_text(content, encoding="utf-8")
        changes[name] = dict(old_lines=len(old.splitlines()), new_lines=len(content.splitlines()),
                             words=len(content.split()), figures=len(re.findall(r"!\[", content)))
    (output / "document_stats.json").write_text(json.dumps(changes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(changes)
