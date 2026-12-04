import cv2
import numpy as np

from .preprocessing import prepare_detection_image, make_masks
from .geometry import rectify_plate
from .segment import segment_chars

def find_candidates(masks, color, gray):
    """
        Tìm, chấm điểm và loại trùng ứng viên từ nhiều mặt nạ
    """

    image_area = gray.size

    saturation = cv2.cvtColor(
        color,
        cv2.COLOR_BGR2HSV,
    )[:, :, 1]

    edges = cv2.Canny(gray, 70, 180)

    candidates = []

    for source, mask in masks.items():
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            rect = cv2.minAreaRect(contour)
            rw, rh = rect[1]

            # Loại khung quá nhỏ
            # -----------------------------------------------------------------
            if min(rw, rh) < 10:
                continue
            # -----------------------------------------------------------------

            x, y, w, h = cv2.boundingRect(contour)

            area_ratio = rw * rh / image_area
            extent = cv2.contourArea(contour) / (rw * rh)

            # Lọc hình học
            # -----------------------------------------------------------------
            if not 0.002 <= area_ratio <= 0.15:
                continue

            if not 0.65 <= w / h <= 6.0:
                continue

            if extent < 0.4:
                continue
            # -----------------------------------------------------------------

            mean_saturation = float(
                saturation[y:y + h, x:x + w].mean()
            )

            edge_density = cv2.countNonZero(
                edges[y:y + h, x:x + w]
            ) / (w * h)

            # Lọc màu và mật độ cạnh
            # -----------------------------------------------------------------
            if mean_saturation > 110:
                continue

            if not 0.035 <= edge_density <= 0.5:
                continue
            # -----------------------------------------------------------------

            # Đếm sơ bộ các thành phần giống ký tự
            _, ink = cv2.threshold(
                gray[y:y + h, x:x + w],
                0,
                255,
                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
            )

            _, _, stats, _ = cv2.connectedComponentsWithStats(
                ink,
                connectivity=8,
            )

            character_count = sum(
                0.18 * h < ch < 0.9 * h
                and 0.015 * w < cw < 0.3 * w
                and area > 8
                for _, _, cw, ch, area in stats[1:]
            )

            score = (
                2 * min(character_count, 10) / 10
                + extent
                + min(edge_density / 0.15, 1)
                + (1 - mean_saturation / 255)
            )

            corners = cv2.boxPoints(rect)

            candidates.append({
                "corners": corners,
                "bbox": cv2.boundingRect(corners),
                "score": float(score),
                "source": source,
                "character_count": int(character_count),
            })

    # Giữ ứng viên điểm cao trước, bỏ các vùng trùng
    unique = []

    for candidate in sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True,
    ):
        duplicated = any(
            box_overlap(candidate["bbox"], other["bbox"]) > 0.8
            for other in unique
        )

        if not duplicated:
            unique.append(candidate)

    return unique

#################################################################################

def draw_candidates(image, candidates):
    """
        Vẽ khung và đánh số các vùng ứng viên trên bản sao ảnh
    """

    annotated = image.copy()

    for index, candidate in enumerate(candidates, start=1):
        x, y, w, h = candidate["bbox"]

        # Vẽ khung bao màu xanh lá
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2,
        )

        # Đánh số để dễ đối chiếu từng ứng viên
        cv2.putText(
            annotated,
            str(index),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated

#################################################################################

def choose_candidate(candidates, image, scales, line_count=2):
    """
        Nắn và segment thử các ứng viên, giữ vùng có bố cục hợp lý
    """

    best_candidate = None
    best_score = -1.0
    scales = np.asarray(scales, dtype=np.float32)

    for candidate in candidates[:20]:
        # Góc ứng viên đang ở ảnh phóng lớn; đổi về ảnh nguồn trước khi nắn.
        corners = candidate["corners"] / scales
        corners[:, 0] = np.clip(corners[:, 0], 0, image.shape[1] - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, image.shape[0] - 1)

        plate = rectify_plate(image, corners)
        segmentation = segment_chars(
            plate,
            line_count=line_count,
        )

        counts = [
            sum(
                character["line"] == index
                for character in segmentation["characters"]
            )
            for index in range(line_count)
        ]

        if line_count == 2:
            valid_layout = (
                3 <= counts[0] <= 4
                and 4 <= counts[1] <= 5
            )
        else:
            valid_layout = 7 <= counts[0] <= 9

        # Loại vùng không tạo được bố cục biển đang hỗ trợ.
        # ---------------------------------------------------------------------
        if not valid_layout:
            continue
        # ---------------------------------------------------------------------

        layout_bonus = (
            2.0 if line_count == 2 and counts[0] == 4 else 0.0
        )
        score = candidate["score"] + layout_bonus

        if score > best_score:
            best_score = score
            best_candidate = {
                "corners": corners,
                "plate": plate,
                "segmentation": segmentation,
                "score": float(score),
                "source": candidate["source"],
            }

    return best_candidate

#################################################################################

def detect_plate(image, line_count=2):
    """
        Tìm biển từ nhiều mặt nạ, kiểm tra bố cục và trả segmentation dùng lại
    """

    color, gray, scales, debug = prepare_detection_image(image)

    masks, mask_debug = make_masks(color, gray)
    debug.update(mask_debug)

    candidates = find_candidates(masks, color, gray)
    # Các bbox ứng viên ở hệ tọa độ ảnh phóng lớn.
    debug["candidates"] = draw_candidates(color, candidates)

    chosen = choose_candidate(
        candidates,
        image,
        scales,
        line_count=line_count,
    )

    # Không chọn vùng sai bố cục chỉ để tạo một chuỗi OCR.
    # ---------------------------------------------------------------------
    if chosen is None:
        return {
            "plate": None,
            "bbox": None,
            "score": None,
            "segmentation": None,
            "debug": debug,
        }
    # ---------------------------------------------------------------------

    corners = chosen["corners"]
    left, top = np.floor(corners.min(axis=0)).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int) + 1

    bbox = (
        int(left),
        int(top),
        int(right - left),
        int(bottom - top),
    )

    annotated = image.copy()
    cv2.polylines(
        annotated,
        [np.rint(corners).astype(np.int32)],
        True,
        (0, 255, 0),
        2,
    )

    debug["raw_plate"] = image[top:bottom, left:right].copy()
    debug["plate"] = chosen["plate"]
    debug["detection"] = annotated

    return {
        "plate": chosen["plate"],
        "bbox": bbox,
        "score": chosen["score"],
        "segmentation": chosen["segmentation"],
        "debug": debug,
    }

##################################################################################

def box_overlap(first, second):
    """
        Tính IoU giữa hai bbox dạng (x, y, w, h)
    """

    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second

    intersection_width = max(
        0,
        min(x1 + w1, x2 + w2) - max(x1, x2),
    )

    intersection_height = max(
        0,
        min(y1 + h1, y2 + h2) - max(y1, y2),
    )

    intersection = intersection_width * intersection_height
    union = w1 * h1 + w2 * h2 - intersection

    return intersection / union
