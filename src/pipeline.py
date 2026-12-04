import argparse
from pathlib import Path
from time import perf_counter

import cv2

from .detect import detect_plate
from .ocr import load_ocr_model, recognize_characters


def read_image(path):
    """Đọc ảnh màu từ đường dẫn."""

    image = cv2.imread(str(path))

    # ---------------------------------------------------------------------
    if image is None:
        raise OSError(f"Không đọc được ảnh: {path}")
    # ---------------------------------------------------------------------

    return image


class PlatePipeline:
    """Điều phối nhận dạng biển số từ ảnh xe."""

    def __init__(self, model_path, line_count=2):
        """Nạp model một lần để dùng cho nhiều ảnh."""

        self.model_path = Path(model_path)
        self.line_count = line_count

        self.model, self.metadata = load_ocr_model(
            self.model_path,
        )

    def process(self, image):
        """Phát hiện biển, tách ký tự và nhận dạng."""

        started = perf_counter()

        # 1. Phát hiện và hiệu chỉnh vùng biển
        detection = detect_plate(image, line_count=self.line_count)

        result = {
            "status": "no_plate",
            "text": "",
            "bbox": detection["bbox"],
            "score": detection["score"],
            "plate": detection["plate"],
            "characters": [],
            "class_ids": [],
            "debug": dict(detection["debug"]),
        }

        # Không có biển để xử lý tiếp
        # ---------------------------------------------------------------------
        if result["plate"] is None:
            result["elapsed_ms"] = (
                perf_counter() - started
            ) * 1000

            return result
        # ---------------------------------------------------------------------

        # 2. Dùng lại segmentation đã giúp detector chọn vùng biển.
        segmentation = detection["segmentation"]

        result["characters"] = segmentation["characters"]
        result["debug"].update(segmentation["debug"])

        # Không có ký tự để nhận dạng
        # ---------------------------------------------------------------------
        if not result["characters"]:
            result["status"] = "no_characters"

            result["elapsed_ms"] = (
                perf_counter() - started
            ) * 1000

            return result
        # ---------------------------------------------------------------------

        # 3. Lấy các ảnh ký tự chuẩn hóa
        images = [
            character["image"]
            for character in result["characters"]
        ]

        # 4. Trích HOG, dự đoán và ghép chuỗi
        recognition = recognize_characters(
            self.model,
            images,
        )

        result["text"] = recognition["text"]
        result["class_ids"] = recognition["class_ids"]

        # Gắn ký tự dự đoán vào thông tin từng crop
        result["characters"] = [
            {
                **character,
                "label": label,
            }
            for character, label in zip(
                result["characters"],
                recognition["labels"],
            )
        ]

        result["status"] = "ok"

        result["elapsed_ms"] = (
            perf_counter() - started
        ) * 1000

        return result

##################################################################################

def main():
    parser = argparse.ArgumentParser(
        description="Nhận dạng biển số bằng model HOG + SVM",
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Đường dẫn ảnh xe",
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Đường dẫn model XML đã train",
    )

    parser.add_argument(
        "--line-count",
        type=int,
        choices=[1, 2],
        default=2,
        help="Số dòng của biển số",
    )

    args = parser.parse_args()

    pipeline = PlatePipeline(
        args.model,
        line_count=args.line_count,
    )

    image = read_image(args.image)
    result = pipeline.process(image)

    print(
        f"Trạng thái: {result['status']}\n"
        f"Biển số: {result['text']}\n"
        f"Số ký tự: {len(result['characters'])}\n"
        f"Bbox: {result['bbox']}\n"
        f"Thời gian: {result['elapsed_ms']:.2f} ms"
    )


if __name__ == "__main__":
    main()
