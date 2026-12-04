"""So sánh crop, nắn có sắp góc và nắn bỏ bước sắp góc.

Mọi biến thể dùng cùng ứng viên. Ảnh crop được resize về rộng 200 để
phân biệt tác dụng nắn với tác dụng phóng ảnh. Không đánh giá OCR.
"""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detect import (
    choose_candidate, crop_plate, find_candidates, order_corners, rectify_plate,
)
from src.preprocessing import make_bright_mask, preprocess


def make_panel(image, heading, detail):
    canvas = np.full((300, 320, 3), 245, dtype=np.uint8)
    scale = min(296 / image.shape[1], 238 / image.shape[0])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    left = (320 - size[0]) // 2
    top = 55 + (238 - size[1]) // 2
    canvas[top:top + size[1], left:left + size[0]] = resized
    for text, y, font_scale in [(heading, 22, .53), (detail, 43, .43)]:
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def compare(image, candidate, name, output):
    raw = crop_plate(image, candidate)
    normalized_crop = cv2.resize(
        raw, (200, round(200 * raw.shape[0] / raw.shape[1])),
        interpolation=cv2.INTER_CUBIC,
    )
    corrected = rectify_plate(image, candidate)
    corners = cv2.boxPoints(cv2.minAreaRect(candidate["contour"]))
    ordered = order_corners(corners)

    # Cố định kích thước đích giống bản đúng: chỉ thay thứ tự góc nguồn.
    height, width = corrected.shape[:2]
    target = np.float32([
        [0, 0], [width - 1, 0],
        [width - 1, height - 1], [0, height - 1],
    ])
    matrix = cv2.getPerspectiveTransform(corners, target)
    unordered = cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Kiểm tra thứ tự góc đầu ra không phụ thuộc 24 hoán vị đầu vào.
    permutation_failures = sum(
        not np.allclose(order_corners(points), ordered, atol=1e-5)
        for points in permutations(corners)
    )
    direction = ordered[1] - ordered[0]
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    roles = ["TL", "TR", "BR", "BL"]
    raw_roles = [
        roles[int(np.argmin(np.linalg.norm(ordered - point, axis=1)))]
        for point in corners
    ]
    row = np.hstack([
        make_panel(normalized_crop, f"{name}: crop only", f"Resize only; estimated tilt {angle:+.2f} deg"),
        make_panel(corrected, "order_corners + rectify_plate", f"Output {width} x {height}; matched corner order"),
        make_panel(unordered, "Warp without order_corners", "Same target size; raw boxPoints order"),
    ])
    for suffix, result in [
        ("crop", raw), ("crop_resized", normalized_crop),
        ("rectified", corrected), ("unordered", unordered),
        ("comparison", row),
    ]:
        cv2.imwrite(str(output / f"{name}_{suffix}.png"), result)
    return row, {
        "sample": name,
        "bbox": [int(value) for value in candidate["bbox"]],
        "crop_size_wh": [raw.shape[1], raw.shape[0]],
        "rectified_size_wh": [width, height],
        "estimated_top_edge_angle_degrees": round(angle, 3),
        "raw_boxpoints_roles": raw_roles,
        "ordered_roles": roles,
        "input_corners": corners.tolist(),
        "ordered_corners": ordered.tolist(),
        "corner_permutations_checked": 24,
        "corner_permutation_failures": permutation_failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/rectification_comparison"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    first_crop = None
    for name in ["0003_07398_b", "040"]:
        image = cv2.imread(str(args.data / "images" / f"{name}.jpg"))
        _, debug = preprocess(image)
        mask, _ = make_bright_mask(debug["gray"])
        candidate = choose_candidate(find_candidates(mask), debug["gray"])
        if candidate is None:
            raise RuntimeError(f"Không tìm được ứng viên cho {name}")
        row, record = compare(image, candidate, name, args.output)
        rows.append(row)
        records.append(record)
        if first_crop is None:
            first_crop = crop_plate(image, candidate)

    # Tình huống kiểm soát: xoay một crop thật 15 độ và biến đổi contour
    # tương ứng, để chỉ khảo sát bước hình học, không đo detector ảnh xoay.
    height, width = first_crop.shape[:2]
    side = int(np.ceil(np.hypot(width, height))) + 40
    canvas = np.full((side, side, 3), 30, dtype=np.uint8)
    x, y = (side - width) // 2, (side - height) // 2
    canvas[y:y + height, x:x + width] = first_crop
    transform = cv2.getRotationMatrix2D(((side - 1) / 2, (side - 1) / 2), 15, 1)
    image = cv2.warpAffine(canvas, transform, (side, side), borderValue=(30, 30, 30))
    contour = np.float32([
        [[x, y]], [[x + width - 1, y]],
        [[x + width - 1, y + height - 1]], [[x, y + height - 1]],
    ])
    contour = cv2.transform(contour, transform)
    candidate = {"contour": contour, "bbox": cv2.boundingRect(contour)}
    row, record = compare(image, candidate, "Controlled rotation 15deg", args.output)
    record["controlled_case"] = "Known transformed crop boundary; detection not run on rotated image"
    rows.append(row)
    records.append(record)
    cv2.imwrite(str(args.output / "overview.png"), np.vstack(rows))
    repo = Path(__file__).resolve().parents[1]
    report = {
        "scope": "Visual comparison, two real detector candidates plus one controlled rotation; no OCR accuracy claim",
        "opencv_version": cv2.__version__,
        "detector_sha256": hashlib.sha256((repo / "src/detect.py").read_bytes()).hexdigest(),
        "records": records,
    }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(records, indent=2, ensure_ascii=False))
    if any(record["corner_permutation_failures"] for record in records):
        raise AssertionError("Kết quả sắp góc thay đổi giữa các hoán vị")


if __name__ == "__main__":
    main()
