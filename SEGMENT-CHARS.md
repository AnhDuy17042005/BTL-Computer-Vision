# Tách và chuẩn hóa ký tự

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

Ví dụ đang dùng: mép rộng **4 pixel**; loại thêm **1704 pixel foreground** theo thành phần. Nếu chữ dính vào viền, bước này có thể làm mất chữ; ảnh `plate_border_removed` giúp nhìn thấy điều đó.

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

Ở ảnh minh họa, đường chia là **y=90**, tạo các khoảng hàng `[(0, 90), (90, 174)]`. Vùng biển phải được cắt đúng trước bước này; projection không sửa được bbox chứa cả dè xe.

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

Trong mỗi dòng, sắp theo x tăng dần; ghép dòng trên trước, dòng dưới sau. Ảnh minh họa giữ **4 + 5** ký tự theo dòng.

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

Ví dụ: `0002_02554_b.jpg`, biển sau nắn **200 × 174**. [Số liệu hiện tại](outputs/current_pipeline/measurements.json). Tham khảo: [OpenCV threshold](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html), [connected components](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).
