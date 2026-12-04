# HOG + SVM: từ ảnh ký tự đến văn bản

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

| Tập | Nhóm biển | Ảnh nguồn | Crop gốc |
| --- | --- | --- | --- |
| train | 71 | 81 | 615 |
| validation | 15 | 18 | 149 |
| test | 15 | 16 | 133 |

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

Dataset hiện có **615 crop train**, tạo **4305 mẫu** trong bộ nhớ. Augmentation không tạo ra lớp chữ chưa có trong dữ liệu nguồn.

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
| Gamma correction | **Tắt** |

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

`X` là float32, `y` là int32; hàng i và nhãn i phải cùng một ảnh. Mã lớp là tên số hóa, không có ý nghĩa khoảng cách. Ma trận train hiện tại có shape **`(4305, 540)`**; hình chỉ dùng chín crop để dễ nhìn.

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

C-SVC nhiều lớp dùng one-vs-one. Model đang xét học **29 lớp**, tương ứng **406 cặp phân biệt**; dự đoán là lớp thắng phiếu, không phải xác suất.

**C thực tế của XML là 1.** `train.py` mặc định truyền `--c=1`; giá trị mặc định 2.5 trong `svm.py` chỉ áp dụng khi gọi hàm mà không truyền C. Bảng alphabet có 36 mã không có nghĩa mọi model đều học đủ 36 lớp.

## 7. Đánh giá crop và đánh giá toàn biển là hai việc khác nhau

$$
A_{char}=\frac{\text{số crop dự đoán đúng}}{\text{tổng crop}},\qquad
A_{plate}=\frac{\text{số ảnh có chuỗi khớp hoàn toàn}}{\text{tổng ảnh nguồn}}.
$$

![Hai loại accuracy](outputs/current_pipeline/hog_07_evaluation.png)

| Tập | Đúng crop / tổng | Đúng toàn biển / tổng |
| --- | --- | --- |
| train | 615/615 (100.0%) | 70/81 (86.4%) |
| validation | 148/149 (99.3%) | 16/18 (88.9%) |
| test | 132/133 (99.2%) | 14/16 (87.5%) |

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

Model minh họa: [SVM-OCR-2026-12-04_18-13-58.xml](models/SVM-OCR-2026-12-04_18-13-58.xml), **29 lớp, 4305 mẫu train theo metadata**.

```bash
pixi run python -B experiments/update_pipeline_docs.py
```

Lệnh chỉ cập nhật tài liệu/ảnh, không train hoặc sửa model. [Số liệu và cấu hình](outputs/current_pipeline/measurements.json), [dự đoán từng ảnh](outputs/current_pipeline/plate_predictions.csv). Tham khảo: [HOGDescriptor](https://docs.opencv.org/5.0/main_modules/classcv_1_1HOGDescriptor.html), [OpenCV SVM](https://docs.opencv.org/4.x/d1/d2d/classcv_1_1ml_1_1SVM.html).
