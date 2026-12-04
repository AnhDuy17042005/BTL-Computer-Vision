"""Biên soạn HOG-SVM.md từ source hiện tại và kết quả hai script minh họa.

    pixi run python -B experiments/build_hog_svm_document.py

Không thay đổi src/, data/ hoặc models/. Các đoạn code hàm được lấy bằng AST.
"""

import ast
import hashlib
import json
from pathlib import Path
import re
import zipfile

REPO=Path(__file__).resolve().parents[1]
OUT=REPO/"outputs/hog_svm_flow"
SECTIONS=[]


def section(title, anchor, body):
    SECTIONS.append((title,anchor,body.strip()))


def code(path, function):
    source=(REPO/path).read_text(encoding="utf-8")
    node=next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==function)
    return (f"\nMã hiện tại: [{path}:{node.lineno}]({path}#L{node.lineno}).\n\n"
            "```python\n"+ast.get_source_segment(source,node)+"\n```\n")


def figure(name, caption):
    return f"\n![{caption}](outputs/hog_svm_flow/{name})\n\n**Hình:** {caption}.\n"


def table(headers, rows):
    return "\n"+" | ".join(headers)+"\n"+" | ".join(["---"]*len(headers))+"\n"+"\n".join(" | ".join(map(str,row)) for row in rows)+"\n"


def main():
    m=json.loads((OUT/"measurements.json").read_text(encoding="utf-8"))
    c=json.loads((OUT/"comparisons.json").read_text(encoding="utf-8"))
    for path,digest in m["source_sha256"].items():
        assert hashlib.sha256((REPO/path).read_bytes()).hexdigest()==digest, path
    assert hashlib.sha256((REPO/m["model"]).read_bytes()).hexdigest()==m["model_sha256"]
    ocr_source=(REPO/"src/ocr.py").read_text(encoding="utf-8")
    hog_configuration=ocr_source[ocr_source.index("HOG_BLOCK ="):ocr_source.index("def extract_hog")].strip()

    section("Vai trò các file và hai giai đoạn chạy", "vai-tro", r"""
Project đã có ảnh biển, ảnh ký tự và model SVM. Muốn hiểu bản chất, cần tách hai việc: **tạo dataset ký tự** và **học bộ phân loại từ dataset đó**. HOG thuộc phần biểu diễn ảnh; SVM thuộc phần học có giám sát.

| File | Trách nhiệm | Không thực hiện |
|---|---|---|
| `dataset.py` | Đọc ảnh nguồn và nhãn cả biển thành `DatasetSample` | Không sinh đặc trưng HOG |
| `split_dataset.py` | Chia theo nhóm chuỗi biển số | Không tách từng chữ để chia ngẫu nhiên |
| `character_dataset.py` | Detect, segment, ghép nhãn đề xuất, lưu/đọc crop | Không huấn luyện SVM |
| `ocr.py` | Cấu hình HOG, tạo đặc trưng, mã hóa nhãn, nạp model OCR | HOG không tự học từ nhãn |
| `svm.py` | Huấn luyện, dự đoán, lưu và nạp SVM | Không biết vị trí biển hoặc thứ tự ký tự |
| `train.py` | Điều phối đọc crop → HOG → train → đánh giá → xuất XML | Không dựng GUI |

```text
CHUẨN BỊ DỮ LIỆU — chạy khi tạo/cập nhật dataset
images/ + labels/
  → load_dataset()
  → split_dataset()
  → build_character_dataset()
      → prepare_character_sample(): đọc ảnh → detect → segment → ghép nhãn
      → save_character_sample(): PNG theo nhãn

HUẤN LUYỆN — chạy với từng cấu hình model
characters/train/
  → load_character_dataset()
  → prepare_training_data()
      → extract_features(): X
      → encode_labels(): y
  → train_svm(X, y, C)
  → predict_svm() trên validation, tùy chọn test
  → save_svm(): XML + metadata
```

Việc tách hai giai đoạn giúp thử `C=1`, `C=10` mà không cần phát hiện biển lại. Có thể xem crop trước khi train. Các script trong tài liệu chỉ tạo minh họa; chúng không thay pipeline trong `src/`.
""")

    section("Hợp đồng dữ liệu: ảnh, chuỗi, vector, ma trận", "hop-dong", r"""
Theo dõi kiểu và shape giúp hiểu các hàm nối với nhau bằng dữ liệu gì.

| Vị trí | Dữ liệu | Ví dụ/shape |
|---|---|---|
| Dataset nguồn | `DatasetSample` | `sample_id`, `image_path`, `label_path`, `text` |
| Nhãn nguồn | Một chuỗi | `"59V107473"` |
| Sau segmentation | Danh sách ảnh nhị phân | Mỗi ảnh `(48,32)`, `uint8` |
| Sau tách nhãn | Danh sách chuỗi một ký tự | `["5","9","V",...]` |
| HOG một ảnh | Vector số thực | `(540,)`, `float32` |
| HOG nhiều ảnh | Ma trận `X` | `(N,540)`, `float32` |
| Nhãn số trước train | Vector `y` | `(N,)`, `int32` |
| Nhãn số đưa vào OpenCV train | Cột | `(N,1)`, `int32` |
| Dự đoán wrapper trả về | Vector mã lớp | `(N,)`, `int32` |

NumPy gọi kích thước theo **cao, rộng**; OpenCV cấu hình `Size` theo **rộng, cao**:

```python
CHAR_SIZE == (32, 48)       # width, height
image.shape == (48, 32)     # height, width
```

Mỗi pixel là một mức sáng; mỗi hệ số HOG là một thành phần mô tả hướng biến thiên sáng. Không có quan hệ “hệ số HOG thứ 5 tức là chữ số 5”. Tên ký tự chỉ xuất hiện ở nhãn `y`.
""")

    section("Vì sao chia theo biển số trước khi tách ký tự?", "chia-theo-bien", r"""
Một biển có thể xuất hiện ở nhiều ảnh. Nếu chia ngẫu nhiên từng ảnh, các lần chụp cùng biển có thể nằm cả train và test. Nếu chia từng crop sau segmentation, thậm chí các chữ của cùng một ảnh có thể lọt sang nhiều tập.

Code hiện tại định nghĩa nhóm bằng `sample.text`: mọi ảnh có cùng chuỗi biển vào cùng tập. Đây là cách ngăn trùng danh tính biển theo nhãn hiện có, không phải bằng chứng rằng đã loại mọi ảnh gần trùng hoặc mọi liên hệ giữa cảnh chụp.

Với tập các ảnh nguồn $S$, nhóm của chuỗi $t$ là:

$$
G_t=\{s\in S\mid s.\mathrm{text}=t\}.
$$

Ta chia tập **nhóm** thành ba phần rời nhau:

$$
T_{train}\cap T_{validation}=T_{train}\cap T_{test}
=T_{validation}\cap T_{test}=\varnothing.
$$

Ảnh trong một tập được lấy bằng hợp các nhóm thuộc tập đó. Những ký tự giống nhau như `0`, `5`, `V` vẫn phải xuất hiện ở nhiều tập để kiểm tra khả năng nhận ra lớp trên những biển khác nhau.
"""+figure("02_group_same_plate.png","Các ảnh nguồn thực tế có cùng chuỗi biển được giữ trong cùng tập"))

    section("Giải thích từng đoạn split_dataset()", "split-dataset", r"""
**Đầu vào:** danh sách `DatasetSample` và `seed`. **Đầu ra:** dictionary có ba danh sách mẫu nguồn.

`groups.setdefault(sample.text, [])` tạo danh sách nếu khóa chưa có; `.append(sample)` thêm ảnh vào nhóm. `sorted(groups)` lấy danh sách khóa theo thứ tự ổn định. Bước sắp xếp tránh việc cùng seed nhưng thứ tự đầu vào khác dẫn đến cách chia khác.

`random.Random(seed)` tạo bộ sinh giả ngẫu nhiên riêng. `shuffle()` trộn danh sách tại chỗ. Seed giữ kết quả tái lập khi dữ liệu và môi trường thuật toán tương ứng được giữ nguyên; thêm/xóa dữ liệu vẫn làm thay đổi split. Tham khảo ngắn về đối tượng bộ sinh riêng trong [Python random](https://docs.python.org/3/library/random.html#random.Random).

Với $G$ nhóm, code dùng:

$$
n_v=\operatorname{round}(0.15G),\qquad
n_t=\operatorname{round}(0.15G),\qquad
n_r=G-n_v-n_t.
$$

`round()` của Python có quy tắc làm tròn về số chẵn khi đúng nửa; không nên mô tả chung là luôn làm tròn `.5` lên. Với dữ liệu hiện tại $G=101$, hai số cần làm tròn đều là $15.15$, nên được 15.

Sau khi shuffle:

```text
plate_texts[0:15]    → validation
plate_texts[15:30]   → test
plate_texts[30:101]  → train
```

Slicing lấy điểm đầu, bỏ điểm cuối. `extend(groups[text])` thêm từng mẫu trong nhóm vào danh sách tương ứng; khác `append(groups[text])`, vốn tạo một phần tử là cả danh sách lồng.

Code trả về các đối tượng mẫu, chưa đọc pixel và chưa ghi file. Tỷ lệ xấp xỉ 70/15/15 là tỷ lệ **nhóm biển**, không bắt buộc là tỷ lệ số ảnh hoặc số ký tự. Đây cũng chưa phải chia cân bằng từng lớp chữ.
"""+code("src/split_dataset.py","split_dataset")+figure("01_split_groups_images.png","So sánh số nhóm biển duy nhất với số ảnh nguồn ở mỗi tập")+
            table(["Tập","Nhóm biển","Ảnh nguồn"],[(n,d["plate_groups"],d["source_images"]) for n,d in m["splits"].items()]))

    section("prepare_character_sample(): từ ảnh nguồn đến các cặp ảnh–nhãn", "prepare-sample", r"""
Hàm nhận một `DatasetSample`. Nó đọc ảnh từ `sample.image_path`, gọi detector, sau đó đưa ảnh biển đã hiệu chỉnh vào segmentation.

Nhãn `sample.text` **không được dùng để dò vị trí biển hoặc để buộc segment ra đúng số vùng**. Nhãn chỉ được dùng sau khi đã có kết quả tách, để kiểm tra số lượng và gán nhãn theo vị trí.

Ví dụ xuyên suốt:

```text
sample_id: 0003_07398_b
text:      59V107473

detect_plate(image)["plate"]
  → segment_chars(plate, line_count=2)["characters"]
  → 9 ảnh chuẩn hóa
  → list("59V107473")
  → 9 cặp (ảnh ký tự, nhãn đề xuất)
```

Segmentation đã sắp xếp theo dòng trên trước, dòng dưới sau; trong dòng từ trái sang phải. List comprehension lấy `character["image"]`, tức ảnh đã normalize, không lấy `raw_image`.

`line_count=2` là giả thiết đầu vào của lần tạo dataset hiện tại. Nó không phải model tự dự đoán số dòng. Nếu tạo dữ liệu biển một dòng, cần truyền tham số phù hợp ở bước chuẩn bị.
"""+figure("03_prepare_one_sample.png","Ảnh nguồn, biển có bbox ký tự và dải chín ảnh chuẩn hóa")+
            code("src/character_dataset.py","prepare_character_sample"))

    section("Các trạng thái và giới hạn của phép kiểm tra số lượng", "trang-thai", r"""
Dictionary `prepared` là một gói dữ liệu trung gian:

| Trường | Vai trò |
|---|---|
| `sample_id` | Dùng để tạo tên file truy về ảnh nguồn |
| `text` | Nhãn cả biển |
| `images` | Crop chuẩn hóa được giữ lại |
| `labels` | Nhãn từng ký tự, cùng thứ tự với `images` |
| `character_count` | Số crop segment tìm được |
| `status` | Kết quả xử lý mẫu |

`pending` chỉ là giá trị ban đầu. `unreadable_image` nghĩa là không đọc được ảnh; `no_plate` nghĩa là detector không chọn được biển; `count_mismatch` nghĩa là số crop khác độ dài nhãn. `proposed` nghĩa là đã ghép nhãn đề xuất, chưa phải xác nhận thủ công.

Điều kiện giữ mẫu:

$$
|\mathrm{images}|=|\mathrm{text}|.
$$

Đây là điều kiện cần cho cách ghép theo vị trí, **không phải điều kiện đủ bảo đảm nhãn đúng**. Ví dụ giả lập dưới đây bỏ crop `V` nhưng lặp một crop `9`: vẫn có chín crop nên phép kiểm tra số lượng không phát hiện được.
"""+figure("27_count_match_label_trap.png","Tình huống giả lập có chủ đích: đủ số crop nhưng một nhãn ghép sai")+
            figure("04_preparation_counts.png","Số ảnh nguồn bị loại vì không tìm thấy biển hoặc lệch số crop")+
            table(["Tập","Nguồn","Không biển","Lệch số crop","Đề xuất"],[(n,d["source_images"],d["preparation_status"].get("no_plate",0),d["preparation_status"].get("count_mismatch",0),d["preparation_status"].get("proposed",0)) for n,d in m["splits"].items()])+r"""
Đồ thị dùng đơn vị ảnh nguồn, không cộng số ký tự vào cùng trục. Chất lượng detector/segment quyết định mẫu nào có cơ hội đi vào tập OCR. Các crop được giữ có thể là một tập dễ hơn toàn bộ ảnh xe ban đầu.
""")

    section("save_character_sample(): tên thư mục chính là nhãn", "save-sample", r"""
Hàm nhận `prepared`, thư mục gốc đầu ra và tên tập. Nó không tự kiểm tra `status`; hàm gọi bên ngoài đã đảm nhiệm điều đó.

```python
zip(prepared["images"], prepared["labels"])
```

ghép hai danh sách theo cùng vị trí. `enumerate()` thêm chỉ số từ 0. Ví dụ crop đầu của `0003_07398_b` có nhãn `5`; đường dẫn sẽ có dạng:

```text
data/characters/<tập của ảnh nguồn>/5/0003_07398_b_00.png
```

`{index:02d}` nghĩa là số nguyên có tối thiểu hai chữ số, như `00`, `01`, `08`. Chỉ số này chạy suốt chuỗi biển, không khởi động lại ở dòng thứ hai.

`Path / name` là phép ghép đường dẫn. `mkdir(parents=True, exist_ok=True)` tạo cả cây thư mục cần thiết, chấp nhận thư mục đã có. `cv2.imwrite()` ghi PNG không mất dữ liệu nén; ảnh vẫn giữ nhị phân như trước khi ghi.

Hàm trả về số crop để cộng thống kê. Phiên bản đơn giản hiện tại không kiểm tra giá trị boolean trả về của `imwrite()`, nên số này là số crop dự định ghi; trong lần thực nghiệm, dataset đọc được đúng số lượng đó.
"""+code("src/character_dataset.py","save_character_sample")+
            figure("05_folder_labels.png","Mỗi crop có vị trí đọc, nhãn ký tự, mã nhãn và đường dẫn PNG tương ứng"))

    section("build_character_dataset(): hai vòng lặp điều phối", "build-dataset", r"""
Vòng lặp ngoài duyệt `train`, `validation`, `test`. Vòng lặp trong xử lý từng ảnh nguồn. Chỉ mẫu có `status == "proposed"` mới được lưu. Đây là phần nối công việc, không có thuật toán nhận dạng mới.

```text
for từng tập:
    đặt bộ đếm về 0
    for từng ảnh nguồn thuộc tập:
        chuẩn bị crop và nhãn
        nếu không ghép được: bỏ qua
        lưu crop; cộng số crop
    ghi bộ đếm của tập
```

`character_count += ...` đếm ảnh **ký tự**, không phải số biển. Một ảnh nguồn có chín ký tự đóng góp chín mẫu SVM.

Đầu ra hiện tại:

```python
{"train": 176, "validation": 35, "test": 45}
```

Hàm không xóa output cũ. Chạy lại cùng dữ liệu/tên file sẽ ghi đè file trùng tên; nếu đổi seed, nhãn hoặc segmentation, những file cũ không còn được tạo vẫn có thể tồn tại. Khi dựng lại dataset khác, dùng output trống hoặc thư mục phiên bản khác để tránh trộn dữ liệu.
"""+code("src/character_dataset.py","build_character_dataset"))

    section("load_character_dataset(): đọc PNG và lấy nhãn từ thư mục", "load-dataset", r"""
Sau khi đã có dataset ký tự, train chỉ cần đọc PNG. Ví dụ gọi với `root="data/characters/train"`.

`root.glob("*/*.png")` tìm đúng một cấp thư mục nhãn dưới root, ví dụ `train/5/file.png`. Nó không quét mọi độ sâu, không đọc TXT và không tìm ảnh JPG. Đây là chủ ý vì hàm lưu tạo PNG theo cấu trúc này.

`sorted()` giúp thứ tự đọc ổn định. Do đường dẫn chứa thư mục nhãn, dữ liệu có thể được đọc theo lớp: hết `0`, đến `1`, ... Điều này không làm lệch cặp ảnh–nhãn vì cả hai được append trong cùng vòng lặp. Pipeline SVM hiện tại không bắt buộc shuffle các hàng trước khi train.

`cv2.IMREAD_GRAYSCALE` tạo ảnh một kênh. `image_path.parent.name` lấy tên thư mục ngay trước file làm nhãn. Ví dụ `train/V/abc_02.png` cho nhãn `"V"`.

```text
images[0] ↔ labels[0]
images[1] ↔ labels[1]
...
```

Hàm không normalize lại; ảnh đã là 32×48 từ giai đoạn chuẩn bị. Chỉ đọc ảnh rồi trích HOG giúp giữ đúng biểu diễn đã được kiểm soát.
"""+code("src/character_dataset.py","load_character_dataset"))

    section("Phân bố lớp thực tế và những lớp SVM chưa học", "phan-bo-lop", r"""
`ALPHABET` định nghĩa 36 nhãn có thể mã hóa. Nó không làm SVM tự có 36 lớp. SVM chỉ học các mã thực sự có mặt trong `y_train`.

Trong dataset hiện tại: 176 crop train, 22 lớp. Các chữ số có nhiều mẫu hơn chữ cái; một số chữ chỉ có một ảnh. Validation có `E`, test có `D`, `X`, nhưng train không có các chữ này.

Một model C-SVC đóng tập nhãn sẽ dự đoán một trong các lớp đã học; nó không tự phát minh lớp `E` chỉ vì chuỗi `ALPHABET` có chữ đó. Mã hóa toàn bộ bảng giúp ánh xạ ổn định, còn khả năng học phụ thuộc dữ liệu.
"""+figure("06_class_distribution.png","Số ảnh của mỗi nhãn trong train, validation và test")+
            figure("15_training_class_gallery.png","Crop đại diện cho từng lớp có mặt trong train, kèm số mẫu")+
            table(["Lớp train","Số mẫu"],m["splits"]["train"]["class_counts"].items())+r"""
Không nên mô tả model này đã được huấn luyện đầy đủ 36 ký tự. Với mục tiêu báo cáo, cần ghi rõ số lớp và quy mô dữ liệu thực tế. Chia theo biển vẫn cần giữ; muốn phủ lớp tốt hơn, nên bổ sung biển chứa các chữ còn thiếu thay vì chuyển cùng một biển sang nhiều tập.
""")

    section("HOG biểu diễn điều gì trong một ảnh ký tự?", "hog-y-tuong", r"""
HOG là Histogram of Oriented Gradients: mô tả phân bố hướng biến thiên mức sáng theo các vùng nhỏ của ảnh. Nét ngang, nét dọc, đường cong tạo ra các mẫu gradient khác nhau ở các vị trí khác nhau.

Ta có thể flatten ảnh 48×32 thành 1536 mức sáng. HOG thay biểu diễn trực tiếp từng pixel bằng 540 hệ số tổng hợp hướng và vị trí. Đây không phải phép nén ảnh có thể giải mã lại chính xác ảnh gốc.

HOG không nhận nhãn khi tính toán. Cho cùng ảnh và cùng cấu hình, nó tạo cùng đặc trưng bất kể ảnh được gắn nhãn gì. Bước có học là SVM dùng các cặp $(\mathbf{x}_i,y_i)$.

Tài liệu gốc của [Dalal và Triggs (2005)](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) giới thiệu mô tả hướng gradient theo lưới vùng và chuẩn hóa cục bộ trên block chồng lấp. Project áp dụng ý tưởng biểu diễn này cho ảnh ký tự đã tách, không triển khai bộ quét phát hiện người của bài báo.

```text
Ảnh → gradient → phiếu hướng → cell/block
    → chuẩn hóa block → nối vector → SVM
```

HOG không có tham số cần “train” như trọng số CNN. Các kích thước cell/block/bin được người lập trình chọn; SVM mới học biên phân loại trong không gian đó.
""")

    section("Gradient: từ pixel sang độ lớn và hướng", "gradient", r"""
Gọi ảnh xám là $I(x,y)$. Với đạo hàm rời rạc trung tâm ở vùng trong ảnh:

$$
G_x(x,y)=I(x+1,y)-I(x-1,y),\qquad
G_y(x,y)=I(x,y+1)-I(x,y-1).
$$

$$
m(x,y)=\sqrt{G_x(x,y)^2+G_y(x,y)^2},\qquad
\theta(x,y)=\operatorname{atan2}(G_y,G_x).
$$

Trong script minh họa, `cv2.Sobel(..., ksize=1)` tạo hai đạo hàm để vẽ. Đây là đạo hàm kernel ngắn, không phải Sobel 3×3 của detector. Tổng hai phiếu/pixel từ `HOG.computeGradient()` đã được đối chiếu bằng số với độ lớn vẽ ra.

Ví dụ: pixel có $G_x=255$, $G_y=0$ thì $m=255$ và hướng 0°. Nếu $G_x=G_y=255$, $m\approx360.624$ và hướng xấp xỉ 45°. Độ lớn gradient có thể vượt 255 dù ảnh đầu vào là `uint8`.

Hướng gradient là hướng thay đổi độ sáng nhanh nhất, gần vuông góc với nét tại biên. Một nét dọc thường tạo gradient ngang ở hai cạnh; không nên gọi histogram 0° là “đếm số nét nằm ngang”.

Ảnh dùng trục $y$ hướng xuống. Quy ước hướng trong hình bám theo tọa độ ảnh, khác hình học với trục $y$ hướng lên.

**Đầu vào của `HOG.compute()` vẫn là ảnh ký tự.** Không truyền ảnh magnitude hoặc ảnh Sobel vào HOG, vì HOG sẽ tính gradient bên trong một lần nữa.
"""+figure("07_hog_gradients.png","Ảnh 5, đạo hàm Gx/Gy, độ lớn, hướng và trường mũi tên gradient"))

    section("Unsigned gradient và hai phiếu cho mỗi pixel", "huong-bin", r"""
`_signedGradient=False` gom hướng đối nhau thành cùng hướng trong khoảng $[0,180^\circ)$. Hai phía sáng–tối đảo chiều có thể khác 180° nhưng cùng hướng unsigned.

$$
\theta_u=\theta\bmod180^\circ.
$$

Với 9 bin, khoảng cách tâm bin là 20°. Trong trace thực tế, tâm các bin là 10°, 30°, ..., 170°. Phiếu nội suy quay vòng ở đầu/cuối; hướng 0° có thể chia cho hai tâm 170° và 10°.

Cách diễn giải phiếu hướng đang kiểm chứng:

$$
q=\frac{\theta_u}{20^\circ}-\frac12,\quad
k=\lfloor q\rfloor,\quad a=q-k.
$$

$$
b_0=k\bmod9,\quad b_1=(k+1)\bmod9,\qquad
v_0=m(1-a),\quad v_1=ma.
$$

Ví dụ lý tưởng $\theta_u=45^\circ$, $m=100$: $q=1.75$, nên 25 vào bin tâm 30° và 75 vào bin tâm 50°. Tổng phiếu vẫn bằng 100. Nội suy làm đặc trưng thay đổi êm hơn khi hướng hơi lệch.

Trong API `computeGradient`, mảng `grad` shape `(48,32,2)` chứa hai trọng số phiếu; nó **không phải** hai kênh `Gx`, `Gy`. Mảng `angleOfs` cùng shape chứa chỉ số hai bin; nó **không phải** ảnh góc tính bằng độ. [OpenCV HOGDescriptor API](https://docs.opencv.org/5.0/main_modules/classcv_1_1HOGDescriptor.html) mô tả hai đầu ra gradient/hướng lượng tử hóa; script lưu chúng trong `hog_trace.npz`.
"""+figure("09_orientation_votes.png","Một pixel biên thực tế và hai bin hướng nhận phiếu")+
            "\nVí dụ đo được từ crop: `"+json.dumps(m["orientation_example"],ensure_ascii=False)+"`.\n")

    section("Cell 8×8 và histogram cục bộ", "cell", r"""
Ảnh 32×48 chia thành 4 cột và 6 hàng cell 8×8, tổng cộng 24 cell. Nếu gộp tất cả phiếu thành một histogram toàn ảnh, ta biết hướng nào nhiều nhưng mất vị trí. Các cell giữ lại thông tin kiểu “nét cong này nằm trên hay dưới ký tự”.

Một mô hình nhập môn dễ hình dung:

$$
h_c(b)=\sum_{p\in c}m_p\,w_b(\theta_p).
$$

Trong đó $w_b$ là trọng số nội suy hướng. Giá trị histogram là tổng độ lớn có trọng số, không chỉ là số pixel và không phải xác suất.

Hình dưới cộng phiếu OpenCV trong từng vùng 8×8 cố định để nhìn cell. **Hình này phục vụ giải thích; chưa có trọng số không gian và Gaussian theo block, nên không được nối trực tiếp thành vector HOG cuối.**
"""+figure("10_cell_histograms_teaching.png","24 histogram hướng vùng 8×8 để minh họa; chưa phải histogram block cuối"))

    section("Block chồng lấp, trọng số không gian và Gaussian", "block", r"""
Một block 16×16 gồm 2×2 cell. Block trượt 8 pixel theo cả hai chiều, nên có chồng lấp. Một khu vực nét có thể xuất hiện trong nhiều block và được chuẩn hóa trong những ngữ cảnh khác nhau.

$$
n_x=\frac{32-16}{8}+1=3,\qquad
n_y=\frac{48-16}{8}+1=5.
$$

Mỗi block có 4 cell × 9 bin = 36 số. Toàn ảnh có 15 block.

Trong script trace, phiếu pixel còn được phân bổ theo vị trí giữa các tâm cell trong block và nhân cửa sổ Gaussian. Mô hình tổng quát:

$$
h_{B,c,b}=\sum_{p\in B}m_p\,
w_b(\theta_p)\,w_c(p)\,g_B(p).
$$

Với $u,v$ là tọa độ pixel cục bộ trong block:

$$
s_x=\frac{u+0.5}{8}-0.5,\quad
s_y=\frac{v+0.5}{8}-0.5,
$$

$$
w_c(u,v)=\max(0,1-|s_x-c_x|)\max(0,1-|s_y-c_y|).
$$

Một pixel có thể góp cho tối đa bốn cell hợp lệ và hai bin hướng. Các cell ở ngoài block không nhận phiếu. Cửa sổ đo lại dùng $\sigma=4$:

$$
g_B(u,v)=\exp\left[-\frac{(u-8)^2+(v-8)^2}{2\cdot4^2}\right].
$$

Đừng nhầm Gaussian trọng số trong descriptor với Gaussian blur tiền xử lý ảnh. Một bên thay ảnh, một bên chỉ thay độ đóng góp của pixel vào histogram.

Các chi tiết thứ tự và trọng số được tham khảo ở [mã nguồn OpenCV HOG](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/hog.cpp), sau đó kiểm chứng bằng vector của OpenCV 5.0.0 đang cài. Script không chép lại toàn bộ HOG để thay hàm production.
"""+figure("08_cells_blocks_stride.png","Lưới cell, block chồng lấp và ID của 15 block")+
            figure("11_block_weights_raw_histograms.png","Cửa sổ Gaussian, trọng số cell trên-trái và histogram thô từng block"))

    section("L2-Hys: chuẩn hóa, chặn và chuẩn hóa lần nữa", "l2-hys", r"""
Hai ảnh có cùng hình nét nhưng khác mức tương phản có thể tạo histogram thô khác biên độ. Chuẩn hóa theo block làm giảm sự phụ thuộc vào cường độ tuyệt đối.

Diễn giải L2 tổng quát thường dùng:

$$
\mathbf{v}=\frac{\mathbf{h}}{\sqrt{\|\mathbf{h}\|_2^2+\varepsilon^2}}.
$$

Sau đó chặn các thành phần quá lớn rồi chuẩn hóa tiếp. Với trace đã đối chiếu trong môi trường hiện tại, các bước số học dùng:

$$
\mathbf{a}=\frac{\mathbf{h}}{\|\mathbf{h}\|_2+0.1d},\quad d=36,
$$

$$
\mathbf{b}=\min(\mathbf{a},0.2),\qquad
\widehat{\mathbf{h}}=\frac{\mathbf{b}}{\|\mathbf{b}\|_2+10^{-3}}.
$$

Phép `min` áp dụng từng thành phần. Công thức nhập môn có $\varepsilon$ giải thích mục đích ổn định số; không nên dùng nó để tuyên bố khớp từng bit với hiện thực thư viện.

**0.2 là ngưỡng ở bước giữa, không phải giới hạn trên của vector cuối.** Sau khi chia lại cho norm, một số thành phần cuối có thể vượt 0.2. Norm block cuối cũng chỉ gần 1 vì có hằng số cộng ở mẫu.

Không có thao tác học trọng số ở đây. Việc chuẩn hóa là phép tính cố định trên từng ảnh, không fit thống kê toàn dataset. Vì vậy, không cần thêm một scaler để hoàn thiện phiên bản pipeline này.
"""+figure("12_l2_hys_normalization.png","Bốn trạng thái của cùng một histogram block: thô, chuẩn hóa lần một, chặn, chuẩn hóa lần hai")+
            f"\nBlock minh họa là **{m['hog_trace']['block_id']}**; hệ số lớn nhất của HOG ảnh này là **{m['hog_trace']['final_max']:.6f}**. Sai lệch lớn nhất giữa trace và `HOG.compute()` là **{m['hog_trace']['max_abs_error']:.3e}** trên đủ 540 hệ số.\n")

    section("Từ 15 block tới vector 540 chiều và thứ tự nối", "540-chieu", r"""
Công thức số chiều tổng quát với các kích thước chia hết như hiện tại:

$$
D=\left(\frac{W-B_w}{S_x}+1\right)
\left(\frac{H-B_h}{S_y}+1\right)
\frac{B_w}{C_w}\frac{B_h}{C_h}K.
$$

Thay số:

$$
D=3\cdot5\cdot2\cdot2\cdot9=540.
$$

Không thể tính `24 cell × 9 = 216` rồi coi đó là descriptor hiện tại: phép tính đó bỏ qua block chồng lấp và chuẩn hóa theo block.

Ở đường tính CPU đã kiểm chứng, ID block là `bx*5 + by`: duyệt các vị trí y trong một cột block rồi sang cột block tiếp theo. Trong block, thứ tự cell cũng theo x ngoài/y trong; mỗi cell có 9 bin.

Một ánh xạ chỉ số phù hợp trace hiện tại:

$$
j=36(5b_x+b_y)+9(2c_x+c_y)+k,
$$

với $b_x\in\{0,1,2\}$, $b_y\in\{0,\ldots,4\}$, $c_x,c_y\in\{0,1\}$, $k\in\{0,\ldots,8\}$.

Project không tự nối descriptor theo công thức này; `HOG.compute()` làm việc đó. Khi train và predict dùng cùng descriptor, thứ tự được giữ nhất quán. Công thức giúp đọc hình và kiểm chứng, không phải lý do để tự đổi thứ tự vector.
"""+figure("13_hog_vector_540.png","Cùng một descriptor thật được hiển thị thành ma trận 15×36 và đường vector 540 chiều"))

    section("extract_hog(): hợp đồng đầu vào và vector một ảnh", "extract-hog", r"""
Hàm yêu cầu ảnh `(48,32)`, `uint8`. `HOG.compute(image)` tính descriptor, `reshape(-1)` biến kết quả thành một chiều và `astype(np.float32)` giữ đúng kiểu dữ liệu học máy.

`reshape(-1)` không tự chọn đặc trưng tốt, không học và không normalize thêm; nó chỉ thay hình dạng mảng. 540 hệ số vẫn có cùng thứ tự.

Một ảnh vào cho một vector. Nếu đưa ảnh biển 200×153 vào đây, bài toán và số cửa sổ HOG sẽ khác. Segmentation/normalization phải hoàn thành trước.

`_gammaCorrection=False` là lựa chọn cấu hình hiện tại; không có bước căn bậc hai mức sáng trong descriptor này. `_signedGradient=False` chọn hướng modulo 180°. Các tham số này phải giống nhau ở train và inference, kể cả khi số chiều trùng nhau.
"""+"\nCấu hình được dùng thực sự trong `ocr.py`:\n\n```python\n"+hog_configuration+"\n```\n"+code("src/ocr.py","extract_hog"))

    section("extract_features(): gom vector thành ma trận X", "ma-tran", r"""
Với $N$ ảnh, ký hiệu vector ảnh thứ $i$ là $\mathbf{x}_i\in\mathbb{R}^{540}$:

$$
X=\begin{bmatrix}
\mathbf{x}_1^T\\
\mathbf{x}_2^T\\
\vdots\\
\mathbf{x}_N^T
\end{bmatrix}\in\mathbb{R}^{N\times540}.
$$

`np.stack(vectors, axis=0)` thêm chiều mẫu, tạo một hàng cho mỗi vector. Không dùng `hstack(vectors)` vì sẽ nối tất cả thành một vector rất dài và làm mất ranh giới mẫu ở đầu vào train.

```text
Ảnh 0 → vector 540 số → X[0, :]
Ảnh 1 → vector 540 số → X[1, :]
...
```

Danh sách rỗng trả về ma trận `(0,540)`; giữ đúng số cột giúp các hàm sau vẫn biết kích thước descriptor. Riêng hàm chuẩn bị train bên ngoài sẽ từ chối tập train rỗng.

Với 176 crop train, ma trận có $176\times540=95\,040$ giá trị. Mỗi `float32` chiếm 4 byte nên riêng phần dữ liệu X là 380160 byte, không tính overhead đối tượng và dữ liệu SVM.
"""+code("src/ocr.py","extract_features")+
            figure("14_feature_matrix_labels.png","Ma trận HOG train thật có 176 hàng và 540 cột, bên cạnh là vector nhãn"))

    section("encode_labels(): nhãn số là mã lớp, không phải đại lượng liên tục", "encode-labels", r"""
Bảng chữ cái cố định:

```python
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_ID = {char: index for index, char in enumerate(ALPHABET)}
ID_TO_CHAR = {index: char for index, char in enumerate(ALPHABET)}
```

Ví dụ:

```text
5 → 5
9 → 9
V → 31

"59V107473" → [5,9,31,1,0,7,4,7,3]
```

Mã lớp không có ý nghĩa khoảng cách: `V=31` không có nghĩa V lớn hơn 5 theo đặc trưng ảnh, và hai mã gần nhau không mặc nhiên là hai hình giống nhau. `C_SVC` xem chúng như nhãn phân loại.

Ánh xạ cố định tránh việc một lần train chỉ có chữ số thì đánh mã khác lần train có thêm chữ cái. Tuy nhiên, bảng ánh xạ đầy đủ vẫn không sinh các mẫu còn thiếu.

`np.asarray(..., dtype=np.int32)` tạo nhãn số nguyên. Khi nhận dạng, dùng `ID_TO_CHAR[int(class_id)]` để giải mã; không dùng `chr(class_id)` vì mã ở đây không phải mã ASCII.
"""+code("src/ocr.py","encode_labels"))

    section("prepare_training_data(): nối X và y đúng hàng", "prepare-training", r"""
Hàm kiểm tra hai danh sách cùng độ dài, không rỗng, sau đó mã hóa nhãn và trích đặc trưng. Bất biến quan trọng:

$$
X_{i,:}\longleftrightarrow y_i\longleftrightarrow\mathrm{images}[i].
$$

Nếu trộn riêng `images` mà không trộn `labels` theo cùng hoán vị, code vẫn có thể chạy và xuất XML nhưng học sai quan hệ. Hàm hiện tại giữ thứ tự đầu vào và không làm điều đó.

Hàm cũng được dùng cho validation/test vì ta cần cả X lẫn nhãn đúng để tính accuracy. Cái tên “training data” không có nghĩa gọi nó trên validation là đã train model: chỉ `model.train()` mới cập nhật SVM.

Khi nhận dạng ảnh mới không có nhãn, chỉ gọi `extract_features(images)` rồi `predict_svm()`. Không cần tạo nhãn giả để gọi `prepare_training_data()`.
"""+code("src/ocr.py","prepare_training_data"))

    section("SVM tuyến tính: siêu phẳng và margin", "svm-margin", r"""
Sau HOG, mỗi ảnh là một điểm trong không gian 540 chiều. SVM tuyến tính tìm biên phân biệt các lớp bằng các tổ hợp tuyến tính của đặc trưng.

Với bài toán hai lớp, dùng nhãn lý thuyết $t_i\in\{-1,+1\}$ để phân biệt với mã OCR 0…35. Hàm quyết định:

$$
f(\mathbf{x})=\mathbf{w}^T\mathbf{x}+b.
$$

Biên quyết định là $f=0$. Hai siêu phẳng margin chuẩn hóa là $f=+1$ và $f=-1$. Khoảng cách có dấu đến biên:

$$
d(\mathbf{x})=\frac{f(\mathbf{x})}{\|\mathbf{w}\|_2},\qquad
\mathrm{margin\ width}=\frac{2}{\|\mathbf{w}\|_2}.
$$

Ở 2D, biên là đường thẳng; ở 540D, đó là siêu phẳng. Hình dưới dùng dữ liệu hai chiều tự tạo để nhìn được margin và ảnh hưởng của C, **không phải** hình chiếu chính xác model OCR.

Các vòng tròn rỗng đánh dấu support vectors của ví dụ. Với soft margin, support vector có thể nằm trên margin, trong margin hoặc bị phân loại sai; không phải tất cả đều nằm đúng trên hai đường $f=\pm1$.

[OpenCV Understanding SVM](https://docs.opencv.org/4.x/d4/db1/tutorial_py_svm_basics.html) cung cấp diễn giải hình học cơ bản của đường phân cách và margin.
"""+figure("16_svm_margin_synthetic.png","Ba SVM trên cùng dữ liệu 2D tổng hợp khi thay C; đây là ví dụ hình học"))

    section("Soft margin, hinge loss và ý nghĩa C", "soft-margin", r"""
Ảnh ký tự có nhiễu, nét dính, thiếu nét và nhãn đề xuất có thể sai. Không nên đòi mọi mẫu đều nằm ngoài margin bằng mọi giá. Bài toán soft-margin nhị phân tiêu chuẩn:

$$
\min_{\mathbf{w},b,\boldsymbol\xi}\;
\frac12\|\mathbf{w}\|_2^2+C\sum_{i=1}^{N}\xi_i
$$

với:

$$
t_i(\mathbf{w}^T\mathbf{x}_i+b)\ge1-\xi_i,\qquad\xi_i\ge0.
$$

Tương đương diễn giải bằng hinge loss:

$$
\ell_i=\max(0,1-t_i f(\mathbf{x}_i)),\qquad
\min_{\mathbf{w},b}\frac12\|\mathbf{w}\|_2^2+C\sum_i\ell_i.
$$

Ba trường hợp cần phân biệt:

| $z=t_i f(x_i)$ | Phân loại | Hinge loss |
|---|---|---|
| $z\ge1$ | Đúng phía, đạt margin | 0 |
| $0<z<1$ | Đúng phía, vẫn vi phạm margin | $1-z$ |
| $z<0$ | Sai phía | $1-z>1$ |

Do đó C không chỉ phạt điểm “đoán sai”; nó phạt mức vi phạm margin. C nhỏ làm chi phí vi phạm tương đối nhẹ hơn, C lớn làm chi phí này nặng hơn. Không có quy luật bảo đảm tăng C luôn tăng accuracy validation hoặc làm dữ liệu sạch hơn.

`C=1` là giá trị khởi đầu hiện tại. Nó không phải xác suất, số vòng lặp hoặc số lớp. Bảng so sánh C ở phần sau chỉ dùng train/validation, giữ nguyên HOG.
"""+figure("17_hinge_loss.png","Hinge loss phân biệt mẫu sai phía với mẫu đúng phía nhưng chưa đủ margin"))

    section("Nhiều lớp: one-vs-one và bỏ phiếu", "multiclass", r"""
OCR có nhiều lớp, trong khi phần hình học vừa giải thích dùng hai lớp. Với C-SVC nhiều lớp, model OpenCV sử dụng các bộ phân biệt từng cặp. Số cặp với K lớp:

$$
M=\binom{K}{2}=\frac{K(K-1)}2.
$$

Train hiện tại có K=22 nên M=231. Đây không phải 36 lớp hay 630 bộ phân biệt chỉ vì `ALPHABET` có 36 ký tự.

Cho một ảnh, mỗi cặp chọn một lớp thắng và tăng một phiếu. Model chọn lớp có nhiều phiếu theo quy tắc hiện thực. Trong trace này, khi bằng phiếu, `argmax` giữ lớp đầu theo thứ tự lớp nội bộ; script kiểm chứng kết quả tái dựng với `model.predict()` trên toàn bộ train.

Trong cách biểu diễn hàm quyết định OpenCV:

$$
f_{ij}(\mathbf{x})=\sum_s\alpha_s K(\mathbf{v}_s,\mathbf{x})-\rho_{ij}.
$$

Với kernel tuyến tính $K(\mathbf{u},\mathbf{v})=\mathbf{u}^T\mathbf{v}$, có thể gộp thành vector trọng số. Chú ý OpenCV trừ `rho`, tương ứng $b=-\rho$ trong công thức lý thuyết.

`getSupportVectors()` của SVM tuyến tính có thể trả các vector nén phục vụ hàm quyết định. Không được nhìn số hàng rồi kết luận đó là số ảnh support gốc. `getUncompressedSupportVectors()` là API khác để đọc các vector trước nén. Xem [OpenCV SVM API](https://docs.opencv.org/4.x/d1/d2d/classcv_1_1ml_1_1SVM.html).

Các phiếu trong hình không phải phân phối xác suất. Tổng phiếu của mọi lớp cho một ảnh là 231, trong khi một lớp thắng tối đa 21 cặp có liên quan đến nó.
"""+figure("18_multiclass_votes.png","Tái dựng phiếu one-vs-one của model OCR thật trên mẫu train đầu tiên")+
            f"\nĐo được: vector nén `{m['svm']['compressed_sv_shape']}`, vector chưa nén `{m['svm']['uncompressed_sv_shape']}`. Toàn bộ {m['svm']['decision_functions']} hàm quyết định của mẫu đầu được lưu trong [ovo_decisions_first_sample.csv](outputs/hog_svm_flow/ovo_decisions_first_sample.csv).\n")

    section("train_svm(): đọc từng nhóm lệnh", "train-svm", r"""
**Chuẩn hóa mảng.** `np.ascontiguousarray(X, dtype=np.float32)` bảo đảm số thực 32 bit và bố trí liên tục trong bộ nhớ. Mảng NumPy sau slicing/transposing có thể không liên tục; gọi hàm này chỉ copy khi cần. `y.reshape(-1,1)` tạo cột N×1.

**Các guard.** Kiểm tra shape, số hàng, ít nhất hai lớp và C dương hữu hạn giúp tránh đầu vào không thể train. Đây không phải một giai đoạn học hay một lần đánh giá accuracy.

**Khởi tạo.** `cv2.ml.SVM_create()` tạo model chưa học. `setType(C_SVC)` chọn phân loại C-SVM; `setKernel(LINEAR)` chọn tích vô hướng; `setC(float(c))` đặt hệ số phạt.

**Điều kiện dừng.** `MAX_ITER | EPS`, giới hạn 10000 và dung sai $10^{-6}$ là tiêu chí cho bộ tối ưu. Không nên gọi 10000 là 10000 epoch qua dữ liệu như neural network. Nó cũng không bảo đảm optimizer phải chạy đủ giới hạn.

**Huấn luyện.** `ROW_SAMPLE` khai báo mỗi hàng X là một mẫu. `model.train()` trả boolean biểu thị lời gọi train thành công, không trả accuracy. Model vẫn có thể train thành công với nhãn xấu hoặc dữ liệu quá ít.

**Trả về.** Đầu ra là đối tượng model; chưa ghi XML. Lưu file là nhiệm vụ riêng của `save_svm()`.

Các mã nhãn OCR có thể không liên tiếp trong subset train; ví dụ thiếu A nhưng có B. C-SVC vẫn phân loại theo các mã thực sự xuất hiện, không cần đánh số lại cho kín.
"""+code("src/svm.py","train_svm"))

    section("predict_svm(): một vector hoặc nhiều hàng", "predict-svm", r"""
Hàm nhận model đã học/nạp và đặc trưng X. Nó không nhận ảnh thô và không tự chạy HOG.

| Đầu vào | Sau điều chỉnh | Đầu ra |
|---|---|---|
| Một vector `(540,)` | `(1,540)` | Một mã trong `(1,)` |
| N vector `(N,540)` | Giữ N hàng | `(N,)` |
| Không có hàng `(0,540)` | Trả sớm | `(0,)` |

`model.getVarCount()` đọc số biến đầu vào đã học, hiện tại là 540. Có đúng 540 cột chỉ bảo đảm kích thước; chưa bảo đảm cấu hình HOG giống lúc train. Vì thế loader OCR còn kiểm tra metadata.

`model.predict(X)` trả một tuple; wrapper lấy mảng `predictions`. Mảng dự đoán của OpenCV biểu diễn mã nhãn dạng số thực, nên code flatten và chuyển về `int32`. Việc chuyển kiểu này không phải làm tròn xác suất.

Sau wrapper:

```python
ids = predict_svm(model, X)
characters = [ID_TO_CHAR[int(class_id)] for class_id in ids]
text = "".join(characters)
```

Đây là ví dụ nối OCR; phần ghép chuỗi chưa nằm trong `predict_svm()`. HOG + SVM hiện tại chưa áp dụng quy tắc vị trí chữ/số của biển để sửa kết quả.
"""+code("src/svm.py","predict_svm"))

    section("save_svm(): lưu model và metadata trong một XML", "save-svm", r"""
Model được dùng lại cần cả tham số SVM lẫn cách hiểu đặc trưng và mã nhãn. Code lưu hai phần trong một file:

```text
opencv_storage
├── opencv_ml_svm: cấu hình, class_labels, vector, decision_functions...
└── ocr_metadata: một chuỗi JSON
    ├── format, version
    ├── alphabet
    ├── hog
    ├── trained_at
    ├── svm
    ├── train_samples, trained_characters
    └── metrics
```

Metadata là thông tin do ứng dụng thêm, không phải trọng số HOG hoặc phần bắt buộc của OpenCV SVM. OpenCV vẫn nạp được node model; loader project đọc thêm node JSON để kiểm tra tương thích.

Trình tự ghi:

1. Tạo thư mục đích nếu cần.
2. `json.dumps()` biến dictionary metadata thành chuỗi.
3. Tạo file tạm `.xml` trong cùng thư mục đích.
4. `model.save()` ghi model vào file tạm.
5. `FileStorage(..., APPEND)` thêm node metadata.
6. Nạp thử model tạm, kiểm tra đã train và số biến.
7. `replace(path)` chuyển file tạm thành tên đích.
8. `finally` dọn file tạm nếu còn.

Mục đích file tạm là tránh thay model đích bằng một file mới ghi dở khi thao tác trước thất bại. Code không thực hiện bảo đảm lưu trữ bền vững trước mọi kiểu mất điện. `finally` chạy cả khi thành công lẫn khi có ngoại lệ; `release()` đóng FileStorage.

Trong thí nghiệm, script chỉ ghi `outputs/hog_svm_flow/roundtrip_demo.xml`. Model gốc trong `models/` không bị ghi đè.
"""+code("src/svm.py","save_svm")+figure("22_xml_roundtrip.png","Sơ đồ lưu/nạp XML và kết quả đối chiếu dự đoán trước–sau"))

    section("load_svm() và load_ocr_model(): hai mức nạp khác nhau", "load-model", r"""
`load_svm()` nạp đối tượng SVM, đọc node metadata nếu có rồi trả `(model, metadata)`. Với XML SVM không có node OCR, metadata là `{}`. Nó chỉ kiểm tra model có thể được nạp và đang ở trạng thái đã học.

`load_ocr_model()` là lớp kiểm tra dành riêng cho project. Nó yêu cầu:

- `format == "hog_svm_ocr"`, `version == 1`;
- bảng `alphabet` giống bảng ánh xạ hiện tại;
- dictionary cấu hình HOG khớp;
- `model.getVarCount()` bằng kích thước descriptor hiện tại.

Hai cấu hình HOG khác nhau vẫn có thể tình cờ cùng số chiều, nên chỉ so sánh 540 là chưa đủ. Ngược lại, XML nạp được bằng OpenCV chưa mặc nhiên nạp được bằng loader OCR nghiêm ngặt nếu thiếu metadata.

Các thông số normalize/threshold ở `segment.py` chưa được lưu đầy đủ trong metadata hiện tại. Khi thay đổi mạnh cách tạo crop, cần xem lại độ tương thích dữ liệu dù HOG config vẫn khớp. Tài liệu này lưu hash source để phân biệt phiên bản thực nghiệm.
"""+code("src/svm.py","load_svm")+code("src/ocr.py","get_hog_config")+code("src/ocr.py","load_ocr_model")+r"""
Round-trip đã kiểm tra model trước/sau lưu cho cùng dự đoán trên train, validation và test; metadata bằng nhau. Điều đó xác nhận lưu/nạp giữ được hành vi của model trên các mẫu đã kiểm tra, không chứng minh khả năng tổng quát hóa.
""")

    section("train.py: entry point, tham số và điều phối", "train-cli", r"""
Chương trình nhận thư mục ký tự, không phải thư mục ảnh xe. Mặc định `--data data/characters`, rồi tự ghép thêm `/train`, `/validation`, `/test`.

`main()` chỉ train bằng tập train. Vòng lặp đánh giá gọi `prepare_training_data()` và `predict_svm()`; không gọi lại `train_svm()` trên validation/test. `--test` chỉ thêm test vào danh sách đánh giá.

Model được lưu sau bước đánh giá nên metadata có thể chứa kết quả vừa đo. Không có `--test` thì metadata mới có validation, dù file test tồn tại.

`build_model_path()` dùng thời gian tại Việt Nam. Tên gồm ngày và giờ đến giây; nếu người dùng chỉ định `--model` thì dùng đúng đường dẫn đó. Hai lần cùng tên đích vẫn có thể ghi đè; tên thời gian không phải một cơ chế quản lý phiên bản tuyệt đối.

```bash
# Tạo PNG ký tự: chạy khi chưa có dataset hoặc khi dựng lại dataset
pixi run python -m src.character_dataset

# Train với C mặc định, đánh giá validation
pixi run python -m src.train

# Thử C trên validation
pixi run python -m src.train --c 10

# Đánh giá cuối với test, sau khi chốt cấu hình
pixi run python -m src.train --c 1 --test
```

Không cần tab train trong GUI. GUI sau này chỉ nạp model, nhận ảnh và hiển thị kết quả. `train.py` tiếp tục là công cụ huấn luyện độc lập.
"""+code("src/train.py","build_model_path")+code("src/train.py","build_parser")+code("src/train.py","main"))

    section("Đánh giá model XML hiện tại: accuracy đang đo cái gì?", "accuracy", r"""
Với nhãn chuẩn $y_i$ và dự đoán $\widehat y_i$, accuracy ký tự:

$$
\mathrm{Accuracy}=\frac1N\sum_{i=1}^N\mathbf{1}[\widehat y_i=y_i].
$$

Trong code, `predictions == y` tạo mảng boolean. `mean()` xem True là 1 và False là 0. `float()` chuyển kết quả thành số thực Python để lưu JSON.

Ví dụ có năm crop, dự đoán đúng bốn crop thì accuracy 80%. Không có phép so sánh xác suất hoặc độ giống vector trong công thức này.
"""+table(["Tập","Đúng","Số crop","Accuracy"],[(n,d["correct"],d["characters"],f"{d['accuracy']:.2%}") for n,d in m["splits"].items()])+
            figure("21_saved_model_accuracy.png","Accuracy của model XML đã được huấn luyện trước lần biên soạn tài liệu")+r"""
Validation chỉ có 35 crop: thay đổi đúng/sai một crop làm accuracy thay đổi khoảng 2.86 điểm phần trăm. Vì vậy 97.14% chưa đủ để khẳng định model ổn định trên dữ liệu lớn. Validation cao hơn train một ít không tự động là lỗi code hay bằng chứng rò rỉ; hai tập nhỏ có độ khó và phân bố khác nhau.

Đây là accuracy so với nhãn thư mục được tạo tự động, trên những ảnh đã qua bộ lọc chuẩn bị dữ liệu. Nó không tính các ảnh nguồn `no_plate`/`count_mismatch`, và chưa đo tỷ lệ đúng toàn biển trên ảnh xe.

Thí nghiệm minh họa có đọc test để giải thích model đã có. Sau khi đã xem test, nếu tiếp tục điều chỉnh dựa trên các lỗi đó thì test không còn là tập hoàn toàn chưa nhìn thấy cho chu kỳ cải tiến ấy.
""")

    section("Confusion matrix và xem các crop dự đoán sai", "confusion", r"""
Accuracy gộp không cho biết lớp nào nhầm lớp nào. Confusion matrix đếm:

$$
C_{ab}=\sum_i\mathbf{1}[y_i=a\land\widehat y_i=b].
$$

Hàng là nhãn thư mục, cột là dự đoán. Ô trên đường chéo là khớp nhãn; ô ngoài đường chéo là khác nhãn. Hình chỉ hiển thị hợp các lớp xuất hiện trong nhãn/dự đoán của từng tập, không giả vờ mọi lớp đều có mẫu kiểm tra.

Khi xem crop sai, có ít nhất ba khả năng: SVM phân loại sai hình chữ sạch; segmentation cắt thiếu/dính nét; hoặc nhãn đề xuất bị gán sai. Chỉ từ một ô confusion không thể phân biệt ba nguyên nhân đó.
"""+figure("19_confusion_matrices.png","Confusion matrix validation và test của model gốc")+
            figure("20_misclassified_crops.png","Toàn bộ crop validation/test có dự đoán khác nhãn thư mục trong lần chạy này")+r"""
`E` trong validation và `D`, `X` trong test là các lớp chưa có trong train. Những crop đó không thể được dự đoán đúng mã lớp bằng model hiện tại. Các lỗi còn lại vẫn cần nhìn ảnh và đối chiếu nhãn nguồn.

Danh sách đường dẫn, nhãn, dự đoán và cờ khớp được lưu trong [predictions.csv](outputs/hog_svm_flow/predictions.csv). Không sửa dataset tự động từ dự đoán model, vì điều đó có thể củng cố các nhãn sai.
""")

    section("So sánh C: thay mức phạt, giữ nguyên dữ liệu và HOG", "compare-c", r"""
Script train lại các model tạm trong bộ nhớ với C từ 0.001 đến 100. Mỗi model chỉ học train; chỉ train và validation được dùng để vẽ đường so sánh. Không ghi đè model gốc.
"""+figure("23_compare_C.png","Accuracy train/validation khi thay C trên cùng dataset ký tự")+
            table(["C","Train","Validation"],[(r["c"],f"{r['train']:.2%}",f"{r['validation']:.2%}") for r in c["C_sweep"]])+r"""
C rất nhỏ cho kết quả thấp ở dataset này. Tăng lên 1 cải thiện rõ rệt. C=10 và 100 khớp toàn bộ train nhưng không tăng validation so với C=1. Không nên chọn C lớn chỉ vì train accuracy đạt 100%.

Validation duy nhất bị sai là lớp E không có trong train, nên đường validation đang chạm một giới hạn do độ phủ nhãn. Bảng này không chứng minh C=1 tối ưu cho mọi dữ liệu; nó chỉ giải thích phản ứng của model trên tập rất nhỏ đang có.
""")

    section("So sánh dùng pixel trực tiếp với dùng HOG", "compare-pixels", r"""
Hai biểu diễn được so sánh:

1. Flatten ảnh 48×32 rồi chia 255: 1536 số thực.
2. HOG hiện tại: 540 số thực.

Cả hai dùng cùng split và SVM tuyến tính C=1. Chia 255 đưa pixel về [0,1] để có baseline rõ ràng; điều này vẫn không làm phân bố/norm hai loại đặc trưng giống nhau. Cùng C không có nghĩa đã tối ưu công bằng từng biểu diễn.
"""+figure("24_compare_pixels_hog.png","Baseline pixel và HOG trên cùng train/validation")+
            table(["Biểu diễn","Số chiều","Train","Validation"],[(r["representation"],r["dimensions"],f"{r['train']:.2%}",f"{r['validation']:.2%}") for r in c["representations"]])+r"""
Kết quả thực tế không cho thấy HOG thắng về validation ở lần này: hai cách đều 34/35. Cần trình bày đúng số liệu thay vì dựng một ví dụ để ép HOG tốt hơn. HOG mô tả hướng và ngữ cảnh cục bộ với ít chiều hơn baseline này; khả năng tổng quát hóa cần được đánh giá trên dữ liệu đa dạng hơn và tham số được chọn riêng.
""")

    section("So sánh hình học HOG: 72, 540 và 2160 chiều", "compare-config", r"""
Thay cell/block làm thay đổi độ chi tiết không gian và số chiều. Thử nghiệm giữ ảnh 32×48, 9 bin, unsigned, gamma off và SVM C=1.
"""+figure("25_compare_HOG_configs.png","So sánh ba cấu hình HOG; model đang sử dụng vẫn là cấu hình 540 chiều")+
            table(["Cấu hình","Block","Stride","Cell","D","Train","Validation"],[(r["name"],r["block"],r["stride"],r["cell"],r["dimensions"],f"{r['train']:.2%}",f"{r['validation']:.2%}") for r in c["HOG_configs"]])+r"""
Cấu hình thô có 1×2 block, mỗi block 36 số, tổng 72. Cấu hình cell 4×4 vẫn có 15 block nhưng mỗi block 4×4 cell × 9 bin = 144 số, tổng 2160.

Thêm chiều chưa làm validation tăng trong lần này. Đổi cấu hình HOG là đổi không gian biểu diễn, cần train model khác và lưu metadata tương ứng. Không đưa vector 72/2160 chiều vào XML 540 chiều. Ngay cả cùng D, thay ý nghĩa/thứ tự đặc trưng vẫn có thể làm model không còn phù hợp.
""")

    section("Thử dịch vị trí, thay tương phản, độ dày nét và đảo màu", "perturbations", r"""
Script tạo các biến thể có kiểm soát từ cùng một crop `5`. Mục tiêu là quan sát descriptor, không phải tự thêm augmentation vào dataset production.

Độ giống giữa hai vector được mô tả bằng cosine:

$$
\operatorname{cos}(\mathbf{x},\mathbf{z})=
\frac{\mathbf{x}^T\mathbf{z}}{\|\mathbf{x}\|_2\|\mathbf{z}\|_2}.
$$

Cosine gần 1 nghĩa là hai vector gần cùng hướng; nó không phải xác suất ký tự đúng. Do làm tròn float32, giá trị tính bằng máy có thể vượt 1 một lượng rất nhỏ; nếu dùng `arccos` phải chặn vào [-1,1].
"""+figure("26_hog_perturbations.png","Ảnh biến thể, dự đoán của model và vector HOG tương ứng")+
            table(["Biến thể","Cosine với gốc","Dự đoán"],[(r["name"],f"{r['cosine']:.6f}",r["predicted"]) for r in c["perturbations"]])+r"""
Giảm mức sáng gần như giữ hướng vector nhờ chuẩn hóa block. Đảo trắng/đen đổi dấu gradient; với unsigned gradient và cấu hình này, descriptor của crop gần như giữ nguyên. Điều đó không có nghĩa mọi bước của toàn pipeline đều bất biến khi đảo màu: detector và threshold có giả thiết khác.

Dịch 2 pixel thay đổi vị trí nét so với cell/block nên HOG thay đổi. Giữ tỷ lệ và căn giữa ảnh ký tự vì vậy vẫn cần thiết. Cùng một crop vẫn được đoán 5 ở các biến thể này không chứng minh mọi lớp đều bền vững như vậy.
""")

    section("Nhìn không gian HOG bằng PCA: chỉ để minh họa", "pca", r"""
Không thể vẽ trực tiếp 540 chiều. Script fit PCA trên X train để lấy hai hướng phương sai lớn nhất rồi chiếu các điểm xuống 2D.

$$
\boldsymbol\mu=\frac1N\sum_i\mathbf{x}_i,\qquad
X_c=X-\mathbf{1}\boldsymbol\mu^T.
$$

$$
X_c=U\Sigma V^T,\qquad V_2=[\mathbf{v}_1,\mathbf{v}_2],\qquad Z=X_cV_2.
$$

Trong NumPy SVD, biến trả về cuối là $V^T$, nên code dùng `basis[:2].T`. Các số trên trục là tỷ lệ phương sai giải thích bởi từng thành phần.

**PCA không nằm trong pipeline OCR hiện tại.** SVM vẫn học và dự đoán 540 chiều. Điểm chồng nhau ở hình 2D không có nghĩa chắc chắn không phân biệt được trong 540D; hình 2D cũng không phải quyết định của model.
"""+figure("28_hog_pca_view_only.png","Chiếu các vector HOG train về 2D chỉ để quan sát phân bố")+
            f"\nHai trục giải thích lần lượt {c['PCA_view_only']['explained_variance_ratio'][0]:.2%} và {c['PCA_view_only']['explained_variance_ratio'][1]:.2%} phương sai, tổng {sum(c['PCA_view_only']['explained_variance_ratio']):.2%}.\n")

    section("Các nhầm lẫn dễ gặp và giới hạn của phiên bản hiện tại", "gioi-han", r"""
| Nhầm lẫn | Cách hiểu đúng |
|---|---|
| Đã xuất XML nghĩa là model nhận tốt mọi biển | XML xác nhận có model được lưu; chất lượng phụ thuộc dữ liệu và đánh giá |
| 36 ký tự trong alphabet nghĩa là model học đủ 36 lớp | Model hiện tại học 22 lớp có trong y train |
| 540 chiều là 540 pixel | Là các hệ số histogram đã chuẩn hóa theo block |
| HOG cần train cùng SVM | Cấu hình HOG cố định; SVM học từ vector và nhãn |
| C càng lớn càng tốt | C đổi mức đánh đổi giữa norm trọng số và vi phạm margin |
| 10000 là số epoch | Là giới hạn lặp tối ưu trong tiêu chí dừng |
| SVM predict trả xác suất | Wrapper trả mã lớp; phiếu one-vs-one không phải xác suất |
| Chặn HOG 0.2 thì hệ số cuối phải ≤0.2 | Có bước chuẩn hóa sau khi chặn |
| Nhãn y=31 nghĩa là ảnh có độ lớn 31 | 31 chỉ là mã của V |
| Accuracy crop là accuracy toàn biển | Chưa tính lỗi detect, segment và điều kiện đúng toàn chuỗi |
| Số crop đúng là nhãn chắc chắn đúng | Có thể mất một ký tự và giữ một vùng sai |
| PCA trong hình là bước đang dùng khi train | Chỉ là phép chiếu để minh họa |

Các giới hạn dữ liệu hiện tại cần ghi rõ: tập train nhỏ; mất cân bằng; có lớp một mẫu; có lớp test chưa học; nhãn đề xuất chưa được xác nhận thủ công; chỉ các ảnh nguồn qua điều kiện detect/segment mới được chuyển thành dataset ký tự.

Chia theo chuỗi biển tránh trùng nhóm theo nhãn nhưng không đảm bảo độc lập theo camera, cảnh chụp hoặc phiên ghi hình. Tài liệu không suy ra những thuộc tính chưa có metadata nguồn.

Mục tiêu hiện tại là hiểu pipeline cổ điển và làm báo cáo. Chưa cần thêm PCA, scaler, kernel mới, hệ thống audit hoặc GUI train để gọi flow này là hoàn chỉnh về chức năng. Cải thiện dữ liệu và nối inference là các công việc tiếp theo có giá trị trực tiếp.
""")

    section("Đoạn diễn giải tham khảo cho báo cáo và thuyết trình", "bao-cao", r"""
> Dữ liệu ảnh biển số được chia thành tập huấn luyện, tập xác thực và tập kiểm tra theo nhóm chuỗi biển số. Cách chia này giữ các ảnh có cùng nhãn biển trong một tập. Trên từng ảnh, hệ thống phát hiện vùng biển, hiệu chỉnh hình học và tách các ký tự theo thứ tự đọc. Những mẫu có số vùng ký tự khớp độ dài nhãn được ghép nhãn đề xuất và lưu thành ảnh chuẩn hóa kích thước 32×48 pixel.

> Mỗi ảnh ký tự được biểu diễn bằng HOG với cell 8×8 pixel, block 16×16 pixel, bước trượt 8×8 pixel và 9 bin hướng gradient unsigned. Có 15 vị trí block, mỗi block chứa 36 hệ số, tạo vector 540 chiều. Các vector được xếp thành ma trận, mỗi hàng tương ứng một mẫu; nhãn ký tự được ánh xạ thành số nguyên theo một bảng cố định.

> Bộ phân loại sử dụng C-SVC với kernel tuyến tính và C=1. SVM chỉ được huấn luyện từ tập train. Sau huấn luyện, hệ thống đánh giá độ chính xác trên ảnh ký tự của validation và test, đồng thời lưu SVM cùng cấu hình HOG, bảng mã nhãn và thông tin thực nghiệm vào một file XML để dùng lại ở giai đoạn nhận dạng.

> Trong phiên bản dữ liệu hiện tại, train có 176 ảnh ký tự thuộc 22 lớp; validation có 35 ảnh; test có 45 ảnh. Model đạt 34/35 trên validation và 33/45 trên test. Những kết quả này là độ khớp với nhãn crop đang lưu, chưa phải tỷ lệ nhận dạng đúng toàn bộ biển số từ ảnh xe, và còn chịu giới hạn bởi nhãn đề xuất, độ phủ lớp và số lượng mẫu nhỏ.

Khi thuyết trình, có thể trình bày theo chuỗi câu hỏi: **Chia dữ liệu thế nào? → Biến ảnh thành số ra sao? → SVM học cái gì? → Kiểm tra bằng dữ liệu nào? → Nạp lại để dùng như thế nào?** Các hình 01, 03, 07, 08, 12, 14, 16, 18 và 19 là bộ rút gọn phù hợp cho slide.
""")

    section("Chạy lại thí nghiệm, danh sách artifact và kiểm chứng", "tai-lap", r"""
Chạy từ thư mục gốc, dùng môi trường project đã có:

```bash
pixi run python -B experiments/explain_hog_svm_flow.py
pixi run python -B experiments/compare_hog_svm.py
pixi run python -B experiments/build_hog_svm_document.py
```

Hai script đầu có `--help`. Script so sánh cần chạy sau script flow để dùng các crop minh họa. Script biên soạn cần cả hai JSON. Các script dùng Matplotlib backend `Agg`, không mở GUI và không cần tải mô hình ngoài.

| Artifact | Nội dung |
|---|---|
| `01_...png` đến `28_...png` | 28 hình phân tích và so sánh |
| `measurements.json` | Kết quả source split, chuẩn bị dữ liệu, HOG, model gốc, round-trip |
| `comparisons.json` | Kết quả C, pixel/HOG, hình học HOG, biến thể ảnh và PCA |
| `source_splits.csv` | Ảnh nguồn, nhãn và tập |
| `preparation.csv` | Trạng thái từng ảnh nguồn và số crop |
| `predictions.csv` | Nhãn/dự đoán trên từng crop đã lưu |
| `ovo_decisions_first_sample.csv` | 231 quyết định từng cặp của mẫu train đầu |
| `comparison_C.csv` | Số liệu quét C trên train/validation |
| `comparison_representations.csv` | Số liệu pixel so với HOG |
| `comparison_HOG_configs.csv` | Số liệu ba cấu hình HOG |
| `hog_trace.npz` | Gradient, phiếu hướng, histogram thô và các bước chuẩn hóa |
| `X_train.npy`, `y_train.npy` | Ma trận và nhãn thực tế của lần minh họa |
| `example_char_00.png`…`08.png`, `example_plate.png` | Các ảnh trung gian của mẫu xuyên suốt |
| `roundtrip_demo.xml` | Bản model minh họa lưu/nạp, không thay model gốc |
| `hog_svm_flow_figures.zip` | 28 hình chính và các bảng/JSON để mang sang báo cáo |

Các kiểm chứng có ý nghĩa được chạy trong script:

- X có đúng `(N,540)`, float32 và hữu hạn; y có int32.
- Trace histogram/chuẩn hóa khớp `HOG.compute()` trên đủ 540 hệ số của crop minh họa.
- Tái dựng one-vs-one khớp `predict_svm()` trên toàn train.
- Mỗi mẫu nhận đúng tổng 231 phiếu từ các cặp.
- Lưu/nạp XML minh họa giữ nguyên metadata và dự đoán trên ba tập.
- Hash `src/` và model gốc được giữ nguyên trong lần chạy.
- Các nhóm chuỗi biển không giao nhau giữa train/validation/test.

Đây là kiểm chứng phép nối và tái lập minh họa, không phải bổ sung một hệ thống kiểm tra lỗi phức tạp vào ứng dụng.

Số liệu là snapshot của source và dữ liệu tại thời điểm chạy. Nếu sửa source, dựng lại dataset hoặc thay model, chạy lại hai script và biên soạn lại tài liệu. Script biên soạn từ chối dùng số liệu nếu hash source/model gốc không khớp.
""")

    section("Tài liệu tham khảo", "tham-khao", r"""
- [Dalal & Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf): nguồn gốc ý tưởng HOG; project không tái tạo thí nghiệm phát hiện người của bài báo.
- [OpenCV 5.0 HOGDescriptor](https://docs.opencv.org/5.0/main_modules/classcv_1_1HOGDescriptor.html): API descriptor và gradient.
- [OpenCV HOG implementation, nhánh 4.x](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/hog.cpp): tham khảo cách sắp xếp và tính histogram; số liệu trong tài liệu được đo lại trên OpenCV 5.0.0 cài trong project, không giả định mọi phiên bản giống hệt.
- [OpenCV SVM API](https://docs.opencv.org/4.x/d1/d2d/classcv_1_1ml_1_1SVM.html): C-SVC, kernel, decision functions, support vectors.
- [OpenCV Understanding SVM](https://docs.opencv.org/4.x/d4/db1/tutorial_py_svm_basics.html): trực quan hình học và margin.
- [Python random.Random](https://docs.python.org/3/library/random.html#random.Random): bộ sinh giả ngẫu nhiên riêng và shuffle.
- Source project: [split_dataset.py](src/split_dataset.py), [character_dataset.py](src/character_dataset.py), [svm.py](src/svm.py), [ocr.py](src/ocr.py), [train.py](src/train.py).
- Các phần trước: [DETECT-PLATE.md](DETECT-PLATE.md), [SEGMENT-CHARS.md](SEGMENT-CHARS.md).

Các đoạn code hàm trong tài liệu được trích trực tiếp từ source project hiện tại. Công thức lý thuyết, hình tổng hợp, histogram cell nhập môn và phép chiếu PCA đã được phân biệt với các phép tính thực sự nằm trong pipeline.
""")

    header="""# HOG–SVM — Giải thích flow chuẩn bị dữ liệu, đặc trưng và huấn luyện OCR

Tài liệu tự học, thuyết trình và viết báo cáo cho project nhận dạng biển số bằng xử lý ảnh cổ điển và HOG + SVM.

- Phạm vi chính: [src/split_dataset.py](src/split_dataset.py), [src/character_dataset.py](src/character_dataset.py), [src/svm.py](src/svm.py).
- Phần nối bắt buộc để hiểu HOG và train: [src/ocr.py](src/ocr.py), [src/train.py](src/train.py).
- Phần trước: [DETECT-PLATE.md](DETECT-PLATE.md) và [SEGMENT-CHARS.md](SEGMENT-CHARS.md).
- Ngày biên soạn: 04/12/2026; múi giờ Việt Nam.
- Model phân tích: [SVM-OCR-2026-12-04_16-06-39.xml](models/SVM-OCR-2026-12-04_16-06-39.xml).
- Minh họa: **28 hình**, dữ liệu đo thực tế và các phép so sánh có kiểm soát.
- Script: [flow](experiments/explain_hog_svm_flow.py), [so sánh](experiments/compare_hog_svm.py), [biên soạn](experiments/build_hog_svm_document.py).
- Số liệu: [measurements.json](outputs/hog_svm_flow/measurements.json), [comparisons.json](outputs/hog_svm_flow/comparisons.json).

**Các số liệu accuracy là trên crop ký tự đang lưu và nhãn đề xuất, chưa phải độ chính xác toàn bộ hệ thống trên ảnh xe. Những hình dùng dữ liệu tổng hợp hoặc phép tính nhập môn được đánh dấu rõ. Mã trong `src/`, dữ liệu gốc và model gốc được giữ nguyên.**

Giữ thư mục `outputs/hog_svm_flow/` theo cùng cấu trúc tương đối khi chuyển tài liệu. Công thức dùng LaTeX `$...$` và `$$...$$`.

## Mục lục

"""
    toc="\n".join(f"{i}. [{title}](#{anchor})" for i,(title,anchor,_) in enumerate(SECTIONS,1))
    body="\n\n".join(f'<a id="{anchor}"></a>\n\n## {i}. {title}\n\n{text}'
                       for i,(title,anchor,text) in enumerate(SECTIONS,1))
    document=header+toc+"\n\n"+body+"\n"
    path=REPO/"HOG-SVM.md"
    path.write_text(document,encoding="utf-8")
    # Kiểm tra link, đủ hình và cân bằng code/math fence.
    images=re.findall(r"!\[[^\]]*\]\(([^)]+)\)",document)
    assert len(images)==28 and len(set(images))==28, len(images)
    for image in images: assert (REPO/image).is_file(), image
    assert document.count("```")%2==0
    assert sum(line.strip()=="$$" for line in document.splitlines())%2==0
    for anchor in re.findall(r"\]\(#([^)]*)\)",document):
        assert f'id="{anchor}"' in document, anchor
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)",document):
        if target.startswith(("http://","https://","#")):
            continue
        assert (REPO/target.split("#")[0]).exists(), target
    files=sorted(OUT.glob("[0-9][0-9]_*.png"))+sorted(OUT.glob("*.csv"))+[OUT/"measurements.json",OUT/"comparisons.json"]
    with zipfile.ZipFile(OUT/"hog_svm_flow_figures.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files: archive.write(file,arcname=file.name)
    print(json.dumps(dict(document=str(path.relative_to(REPO)),sections=len(SECTIONS),
                          lines=len(document.splitlines()),bytes=path.stat().st_size,
                          images=len(images),code_blocks=document.count("```")//2,
                          display_equations=sum(line.strip()=="$$" for line in document.splitlines())//2,
                          checked_sources=len(m["source_sha256"])),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
