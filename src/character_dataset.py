import cv2
from pathlib import Path

from .detect import detect_plate
from .dataset import load_dataset
from .split_dataset import split_dataset


def prepare_character_sample(sample, line_count=2):
    """
        Tạo các crop và nhãn đề xuất từ một ảnh-nhãn nguồn
    """

    prepared = {
        "sample_id": sample.sample_id,
        "text": sample.text,
        "images": [],
        "labels": [],
        "character_count": 0,
        "status": "pending",
    }

    image = cv2.imread(str(sample.image_path))

    detection = detect_plate(image, line_count=line_count)

    # Kiểm tra kết quả tìm biển
    # ---------------------------------------------------------------------
    if detection["plate"] is None:
        prepared["status"] = "no_plate"
        return prepared
    # ---------------------------------------------------------------------

    segmentation = detection["segmentation"]

    images = [
        character["image"]
        for character in segmentation["characters"]
    ]

    prepared["character_count"] = len(images)

    # Kiểm tra khả năng ghép crop với nhãn theo vị trí
    # ---------------------------------------------------------------------
    if len(images) != len(sample.text):
        prepared["status"] = "count_mismatch"
        return prepared
    # ---------------------------------------------------------------------

    prepared["images"] = images
    prepared["labels"] = list(sample.text)
    prepared["status"] = "proposed"

    return prepared

##################################################################################

def save_character_sample(prepared, output_dir, split_name):
    """
        Lưu ảnh ký tự vào thư mục tương ứng với nhãn
    """
    
    output_dir = Path(output_dir)
    sample_id = prepared["sample_id"]

    for index, (image, label) in enumerate(
        zip(prepared["images"], prepared["labels"])
    ):
        label_dir = output_dir / split_name / label
        label_dir.mkdir(parents=True, exist_ok=True)

        image_path = label_dir / f"{sample_id}_{index:02d}.png"
        cv2.imwrite(str(image_path), image)

    return len(prepared["images"])

#################################################################################

def build_character_dataset(splits, output_dir="data/characters", line_count=2):
    """
        Tạo dataset ký tự từ các tập ảnh nguồn
    """

    counts = {}

    for split_name, samples in splits.items():
        character_count = 0

        for sample in samples:
            prepared = prepare_character_sample(
                sample,
                line_count=line_count,
            )

            # Chỉ dùng mẫu ghép được ảnh ký tự với nhãn
            # ---------------------------------------------------------------------
            if prepared["status"] != "proposed":
                continue
            # ---------------------------------------------------------------------

            character_count += save_character_sample(
                prepared,
                output_dir,
                split_name,
            )

        counts[split_name] = character_count

    return counts

#################################################################################

def load_character_dataset(root):
    """
        Đọc ảnh ký tự và lấy nhãn từ tên thư mục
    """

    root = Path(root)

    images = []
    labels = []

    for image_path in sorted(root.glob("*/*.png")):
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        label = image_path.parent.name

        images.append(image)
        labels.append(label)

    return images, labels

#################################################################################

if __name__ == "__main__":
    samples = load_dataset("data")
    splits = split_dataset(samples, seed=42)

    counts = build_character_dataset(
        splits,
        output_dir="data/characters",
        line_count=2,
    )

    print(f"Số ảnh ký tự đã lưu: {counts}")
