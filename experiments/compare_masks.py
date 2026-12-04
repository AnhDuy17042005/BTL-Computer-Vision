"""So sánh vùng ứng viên; không sửa detector hoặc dữ liệu nguồn.

Các khung tham chiếu bên dưới được khoanh tay xấp xỉ để chẩn đoán trên
8 ảnh minh họa. Best IoU đo ứng viên tốt nhất so với khung tham chiếu,
không phải kết quả của thuật toán tự chọn biển hoặc độ chính xác dataset.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detect import preprocess, compute_gradient, make_mask, find_candidates


REFERENCE_BOXES = {
    "0000_05696_b": (190, 24, 84, 70),
    "0003_07398_b": (207, 200, 73, 58),
    "0014_02176_b": (177, 134, 84, 65),
    "0047_00970_b": (188, 159, 64, 52),
    "0054_06669_b": (168, 67, 80, 66),
    "020": (212, 150, 83, 72),
    "040": (174, 76, 76, 69),
    "068": (145, 184, 80, 67),
}


def make_bright_mask(gray):
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def iou(first, second):
    x, y, w, h = first
    a, b, c, d = second
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(
        0, min(y + h, b + d) - max(y, b)
    )
    return intersection / (w * h + c * d - intersection)


def box(image, bbox, color, thickness=2):
    x, y, w, h = bbox
    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, thickness)


def panel(image, title):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result = cv2.copyMakeBorder(
        image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245)
    )
    cv2.putText(result, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return result


def show_candidates(image, candidates, reference):
    result = image.copy()
    for candidate in candidates:
        box(result, candidate["bbox"], (150, 150, 150), 1)
    if candidates:
        best = max(candidates, key=lambda candidate: iou(candidate["bbox"], reference))
        box(result, best["bbox"], (0, 255, 0), 2)
    box(result, reference, (0, 200, 255), 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mask_comparison"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    kernels = [(17, 7), (5, 5), (9, 3), (9, 5), (17, 3), (17, 11), (25, 7)]

    for sample_id, reference in REFERENCE_BOXES.items():
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.jpg"))
        enhanced, debug = preprocess(image)
        gradient = compute_gradient(enhanced)
        edge_mask, _ = make_mask(gradient)
        bright_mask = make_bright_mask(debug["gray"])
        methods = {
            f"edge_{w}x{h}": find_candidates(make_mask(gradient, (w, h))[0])
            for w, h in kernels
        }
        methods["bright_5x5"] = find_candidates(bright_mask)
        methods["combined_17x7"] = methods["edge_17x7"] + methods["bright_5x5"]
        by_method = {}
        for method, candidates in methods.items():
            best = max(candidates, key=lambda c: iou(c["bbox"], reference), default=None)
            record = {
                "sample_id": sample_id,
                "method": method,
                "candidate_count": len(candidates),
                "best_proposal_iou": round(iou(best["bbox"], reference), 4) if best else 0.0,
                "best_bbox": list(best["bbox"]) if best else None,
                "reference_bbox": list(reference),
            }
            records.append(record)
            by_method[method] = record

        original = image.copy()
        box(original, reference, (0, 200, 255), 2)
        edge_candidates = methods["edge_17x7"]
        bright_candidates = methods["bright_5x5"]
        edge_iou = by_method["edge_17x7"]["best_proposal_iou"]
        bright_iou = by_method["bright_5x5"]["best_proposal_iou"]
        comparison = np.hstack([
            panel(original, f"{sample_id}: manual reference (yellow)"),
            panel(show_candidates(image, edge_candidates, reference),
                  f"Edge 17x7: {len(edge_candidates)} regions; best IoU={edge_iou:.2f}"),
            panel(show_candidates(image, bright_candidates, reference),
                  f"Bright 5x5: {len(bright_candidates)} regions; best IoU={bright_iou:.2f}"),
        ])
        masks = np.hstack([
            panel(gradient, "Sobel X magnitude"),
            panel(edge_mask, "Edge threshold + close 17x7"),
            panel(bright_mask, "Gray threshold + close 5x5"),
        ])
        cv2.imwrite(str(args.output / f"{sample_id}_comparison.jpg"), comparison)
        cv2.imwrite(str(args.output / f"{sample_id}_stages.jpg"), np.vstack([comparison, masks]))

    summary = {}
    for method in methods:
        rows = [record for record in records if record["method"] == method]
        summary[method] = {
            "illustrative_images": len(rows),
            "images_with_proposal_iou_ge_0.5": sum(r["best_proposal_iou"] >= .5 for r in rows),
            "images_with_proposal_iou_ge_0.7": sum(r["best_proposal_iou"] >= .7 for r in rows),
            "mean_candidate_count": round(float(np.mean([r["candidate_count"] for r in rows])), 2),
        }
    report = {
        "scope": "8 illustrative images with approximate manually drawn boxes; not a detector benchmark",
        "selection": "Best candidate chosen using reference ONLY for diagnosis, not an implemented detector",
        "opencv_version": cv2.__version__,
        "detector_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "src/detect.py").read_bytes()
        ).hexdigest(),
        "iou_definition": "intersection area divided by union area of the candidate and manual reference boxes",
        "records": records,
        "summary": summary,
    }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output / "results.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
