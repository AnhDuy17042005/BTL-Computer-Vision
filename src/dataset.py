from dataclasses import dataclass
from pathlib import Path
from collections import Counter

from .features import PLATE_PATTERN

import cv2


# Các định dạng ảnh được chấp nhận
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class DatasetSample:
    """Lưu thông tin của một cặp ảnh và nhãn."""

    sample_id: str
    image_path: Path
    label_path: Path
    text: str

#################################################################################

def load_dataset(root):
    """
        Đọc các cặp ảnh-nhãn từ thư mục dataset
    """

    root = Path(root)

    image_dir = root / "images"
    label_dir = root / "labels"

    # Kiểm tra hai thư mục đầu vào
    # ---------------------------------------------------------------------
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {image_dir}")

    if not label_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {label_dir}")
    # ---------------------------------------------------------------------

    samples = []

    # Duyệt các file theo thứ tự tên
    for image_path in sorted(image_dir.iterdir()):

        # Ghép ảnh với file TXT cùng tên
        sample_id = image_path.stem     # Lấy tên bỏ đuôi
        label_path = label_dir / f"{sample_id}.txt"

        # Đọc chuỗi biển số và bỏ khoảng trắng ở hai đầu
        text = label_path.read_text(encoding="utf-8").strip()

        # Tạo một mẫu và thêm vào danh sách
        sample = DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            label_path=label_path,
            text=text,
        )

        samples.append(sample)

    return samples

#################################################################################

def audit_dataset(root):
    """
        Kiểm tra ảnh, nhãn và trả về báo cáo; không sửa dữ liệu
    """

    root = Path(root)
    image_dir = root / "images"
    label_dir = root / "labels"

    errors = []
    dimensions = Counter()
    plate_counts = Counter()

    # Liệt kê ảnh và nhãn độc lập để tìm được cả nhãn thừa
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    label_paths = sorted(
        path
        for path in label_dir.iterdir()
        if path.is_file() and path.suffix == ".txt"
    )

    # Đếm số file ứng với từng mã mẫu
    image_ids = Counter(path.stem for path in image_paths)
    label_ids = Counter(path.stem for path in label_paths)

    # ---------------------------------------------------------------------
    for sample_id, count in image_ids.items():
        if count > 1:
            errors.append(f"Trùng mã ảnh: {sample_id}")

    for sample_id, count in label_ids.items():
        if count > 1:
            errors.append(f"Trùng mã nhãn: {sample_id}")
    # ---------------------------------------------------------------------

    # Đối chiếu mã mẫu giữa hai thư mục
    missing_labels = image_ids.keys() - label_ids.keys()
    missing_images = label_ids.keys() - image_ids.keys()

    # ---------------------------------------------------------------------
    for sample_id in sorted(missing_labels):
        errors.append(f"Ảnh thiếu nhãn: {sample_id}")

    for sample_id in sorted(missing_images):
        errors.append(f"Nhãn thiếu ảnh: {sample_id}")
    # ---------------------------------------------------------------------

    # Kiểm tra khả năng đọc ảnh và thống kê kích thước
    # ---------------------------------------------------------------------
    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            errors.append(f"Không đọc được ảnh: {image_path.name}")
            continue

        height, width = image.shape[:2]
        dimensions[f"{width}x{height}"] += 1
    # ---------------------------------------------------------------------

    # Kiểm tra nội dung nhãn
    # ---------------------------------------------------------------------
    for label_path in label_paths:
        try:
            text = label_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as error:
            errors.append(
                f"Không đọc được nhãn {label_path.name}: {error}"
            )
            continue

        if not text:
            errors.append(f"Nhãn rỗng: {label_path.name}")
            continue

        if PLATE_PATTERN.fullmatch(text) is None:
            errors.append(
                f"Nhãn sai định dạng: {label_path.name} -> {text}"
            )
            continue

        if label_path.stem in image_ids:
            plate_counts[text] += 1
    # ---------------------------------------------------------------------

    if not image_paths:
        errors.append("Dataset không có ảnh")

    paired_ids = image_ids.keys() & label_ids.keys()

    return {
        "ok": len(errors) == 0,
        "image_count": len(image_paths),
        "label_count": len(label_paths),
        "paired_count": len(paired_ids),
        "unique_plates": len(plate_counts),
        "dimensions": dict(dimensions),
        "errors": errors,
    }