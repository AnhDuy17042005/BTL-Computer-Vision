import cv2
import numpy as np

CHAR_SIZE = (32, 48)

def threshold_plate(plate):
    """
        Nhị phân hóa ảnh biển thành chữ trắng trên nền đen
    """

    # Kiểm tra ảnh biển đầu vào
    # ---------------------------------------------------------------------
    if plate is None or plate.size == 0:
        raise ValueError("Ảnh biển không được rỗng")
    # ---------------------------------------------------------------------

    # Chuyển ảnh biển BGR sang mức xám
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # Giảm dao động mức xám nhỏ trước khi phân ngưỡng
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Phân ngưỡng theo vùng lân cận, đưa nét tối thành trắng
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        7,
    )

    debug = {
        "plate_gray": gray,
        "plate_blurred": blurred,
        "plate_binary": binary,
    }

    return binary, debug

#################################################################################

def clear_outer_border(binary, margin_ratio=0.025):
    """
        Xóa dải mép và các thành phần viền còn chạm vùng trong
    """

    margin_cleaned = binary.copy()

    height, width = binary.shape

    margin = max(
        2,
        round(min(height, width) * margin_ratio),
    )

    # Xóa dải mép ngoài
    margin_cleaned[:margin, :] = 0
    margin_cleaned[-margin:, :] = 0
    margin_cleaned[:, :margin] = 0
    margin_cleaned[:, -margin:] = 0

    # Xóa các thành phần còn tiếp xúc ranh giới vùng trong
    cleaned, removed = remove_border_components(
        margin_cleaned,
        margin,
    )

    debug = {
        "plate_margin_cleaned": margin_cleaned,
        "plate_border_removed": removed,
        "plate_border_cleaned": cleaned,
    }

    return cleaned, debug

#################################################################################

def split_lines(binary, line_count=2):
    """
        Trả các khoảng hàng thuộc từng dòng, theo thứ tự trên xuống
    """

    height = binary.shape[0]

    # Biển một dòng: giữ toàn bộ chiều cao
    if line_count == 1:
        return [(0, height)]

    # Kiểm tra số dòng được yêu cầu
    # ---------------------------------------------------------------------
    if line_count != 2:
        raise ValueError("Chỉ hỗ trợ biển một hoặc hai dòng")
    # ---------------------------------------------------------------------

    # Đếm số pixel trắng trên từng hàng
    projection = (binary > 0).sum(axis=1).astype(float)

    # Làm trơn biểu đồ bằng trung bình trượt 5 hàng
    smoothed = np.convolve(
        projection,
        np.ones(5) / 5,
        mode="same",
    )

    # Chỉ tìm khoảng trống trong vùng giữa biển
    start = int(height * 0.35)
    end = int(height * 0.65)

    # Tìm hàng có giá trị thấp nhất trong vùng khảo sát
    middle = start + int(
        np.argmin(smoothed[start:end])
    )

    return [
        (0, middle),
        (middle, height),
    ]

#################################################################################

def extract_characters(binary, start, end, line_index):
    """
        Tách các thành phần giống ký tự trong một dòng
    """

    # Cắt dòng cần xử lý
    line = binary[start:end, :]
    line_height, line_width = line.shape

    # Gán nhãn các thành phần foreground
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        line,
        connectivity=8,
    )

    characters = []

    # Bỏ thành phần background có nhãn 0
    for component_id, component in enumerate(stats[1:], start=1):
        x, y, w, h, area = map(int, component)

        # Lọc theo kích thước và hình dạng
        # ---------------------------------------------------------------------
        if h < 0.4 * line_height:
            continue

        if w < max(3, 0.025 * line_width):
            continue

        if w > 0.3 * line_width:
            continue

        if area < 12 or h / w < 0.9:
            continue
        # ---------------------------------------------------------------------

        # Những vùng nằm gần hai cạnh của ảnh biển
        near_side = (
            x < 0.05 * line_width
            or x + w > 0.95 * line_width
        )

        # ---------------------------------------------------------------------
        if near_side and w < 0.04 * line_width:
            continue
        # ---------------------------------------------------------------------

        # Chỉ lấy pixel thuộc đúng thành phần hiện tại
        component_mask = (
            labels[y:y + h, x:x + w] == component_id
        )

        crop = np.where(
            component_mask,
            255,
            0,
        ).astype(np.uint8)

        characters.append({
            "image": crop,
            "bbox": (x, y + start, w, h),
            "line": line_index,
        })

    return sorted(
        characters,
        key=lambda character: character["bbox"][0],
    )

#################################################################################

def normalize_character(image):
    """
        Giữ tỷ lệ, căn giữa ký tự trên nền đen 32x48
    """

    # Kiểm tra ảnh đầu vào
    # ---------------------------------------------------------------------
    if image is None or image.size == 0 or image.ndim != 2:
        raise ValueError(
            "Cần ảnh ký tự nhị phân một kênh, không rỗng"
        )
    # ---------------------------------------------------------------------

    target_width, target_height = CHAR_SIZE

    # Tạo ảnh nền đen
    canvas = np.zeros(
        (target_height, target_width),
        dtype=np.uint8,
    )

    # Tìm các pixel foreground
    points = cv2.findNonZero(image)

    # Xử lý ảnh không có nét trắng
    # ---------------------------------------------------------------------
    if points is None:
        return canvas
    # ---------------------------------------------------------------------

    # Cắt sát phần foreground
    x, y, w, h = cv2.boundingRect(points)
    crop = image[y:y + h, x:x + w]

    # Chừa khoảng đệm tối thiểu quanh ký tự
    padding = 2

    inner_width = target_width - 2 * padding
    inner_height = target_height - 2 * padding

    # Dùng cùng hệ số cho hai chiều để giữ tỷ lệ
    scale = min(
        inner_width / w,
        inner_height / h,
    )

    new_width = max(1, round(w * scale))
    new_height = max(1, round(h * scale))

    resized = cv2.resize(
        crop,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST,
    )

    # Tính vị trí đặt ký tự vào giữa canvas
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2

    canvas[
        top:top + new_height,
        left:left + new_width,
    ] = resized

    return canvas

#################################################################################
"""
    Main function to segment characters from a license plate image
"""
def segment_chars(plate, line_count=2):
    """
        Tách và chuẩn hóa ký tự theo thứ tự đọc
    """

    # Nhị phân hóa ảnh biển
    binary, debug = threshold_plate(plate)

    # Xử lý dải mép ngoài
    cleaned, border_debug = clear_outer_border(binary)
    debug.update(border_debug)

    # Xác định khoảng hàng của từng dòng
    regions = split_lines(
        cleaned,
        line_count=line_count,
    )

    characters = []
    lines = []

    # Ảnh màu để vẽ kết quả, giữ nguyên ảnh đầu vào
    annotated = plate.copy()

    for line_index, (start, end) in enumerate(regions):
        # Lưu ảnh nhị phân của dòng
        line_image = cleaned[start:end, :].copy()

        lines.append(line_image)
        debug[f"line_{line_index}"] = line_image

        # Lấy ký tự theo thứ tự trái sang phải
        line_characters = extract_characters(
            cleaned,
            start,
            end,
            line_index,
        )

        for character_index, character in enumerate(line_characters):
            raw_image = character["image"]
            normalized = normalize_character(raw_image)

            characters.append({
                **character,
                "raw_image": raw_image,
                "image": normalized,
                "index": character_index,
            })

            # Vẽ vị trí ký tự trên ảnh biển
            x, y, w, h = character["bbox"]

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w - 1, y + h - 1),
                (0, 255, 0),
                1,
            )

            cv2.putText(
                annotated,
                f"{line_index + 1}.{character_index + 1}",
                (x, max(12, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    debug["segmented_plate"] = annotated

    # Chỉ ghép ảnh khi danh sách ký tự không rỗng
    # ---------------------------------------------------------------------
    if characters:
        debug["normalized_characters"] = np.hstack([
            character["image"]
            for character in characters
        ])
    # ---------------------------------------------------------------------

    return {
        "characters": characters,
        "lines": lines,
        "line_regions": regions,
        "debug": debug,
    }

##################################################################################

def remove_border_components(binary, margin):
    """
        Loại thành phần foreground chạm mép vùng trong
    """

    cleaned = binary.copy()
    removed = np.zeros_like(binary)

    height, width = binary.shape

    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    # Bỏ thành phần background có nhãn 0
    for component_id, component in enumerate(
        stats[1:],
        start=1,
    ):
        x, y, w, h, _ = map(int, component)

        touches_border = (
            x <= margin
            or y <= margin
            or x + w >= width - margin
            or y + h >= height - margin
        )

        # Loại toàn bộ thành phần chạm mép vùng trong
        # ---------------------------------------------------------------------
        if touches_border:
            component_mask = labels == component_id

            cleaned[component_mask] = 0
            removed[component_mask] = 255
        # ---------------------------------------------------------------------

    return cleaned, removed
