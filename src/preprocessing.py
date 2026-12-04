import cv2


def compute_gradient(gray):
    """
        Làm nổi bật sự thay đổi mức xám theo trục x
    """

    gradient_x = cv2.Sobel(
        gray,
        ddepth=cv2.CV_32F,
        dx=1,
        dy=0,
        ksize=3,
    )

    gradient = cv2.convertScaleAbs(gradient_x)

    return gradient

#################################################################################

def make_edge_mask(gray, kernel_size=(17, 7)):
    """
        Tạo mặt nạ từ gradient theo chiều ngang
    """

    # Làm nổi bật các biên dọc của ký tự
    gradient = compute_gradient(gray)

    # Giữ những vị trí có gradient mạnh
    _, binary = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )

    # Nối các vùng cạnh gần nhau
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        kernel_size,
    )

    mask = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
    )

    debug = {
        "gradient": gradient,
        "edge_binary": binary,
        "edge_mask": mask,
    }

    return mask, debug

#################################################################################

def make_bright_mask(
    gray,
    kernel_size=(5, 5),
    threshold=0,
):
    """Tạo mặt nạ sáng; threshold=0 biểu thị dùng Otsu."""

    mode = cv2.THRESH_BINARY

    if threshold == 0:
        mode |= cv2.THRESH_OTSU

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        mode,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        kernel_size,
    )

    mask = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
    )

    debug = {
        "bright_binary": binary,
        "bright_mask": mask,
    }

    return mask, debug


#################################################################################

def make_bright_masks(gray, levels=(0, 120, 160, 200)):
    """Tạo các mặt nạ sáng độc lập từ nhiều ngưỡng."""

    masks = {}
    debug = {}

    for level in levels:
        mask, mask_debug = make_bright_mask(
            gray,
            threshold=level,
        )

        name = (
            "bright_otsu"
            if level == 0
            else f"bright_{level}"
        )

        masks[name] = mask

        debug[f"{name}_binary"] = (
            mask_debug["bright_binary"]
        )

        debug[f"{name}_mask"] = mask

    return masks, debug

##################################################################################

def prepare_detection_image(image, scale=2.0, timestamp_region=(0.55, 0.94, 1.0, 1.0)):
    """
        Chuẩn bị ảnh và hệ số đổi tọa độ cho detector
    """

    # ---------------------------------------------------------------------
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào không được rỗng")
    # ---------------------------------------------------------------------

    height, width = image.shape[:2]

    # Giữ nguyên ảnh nguồn
    masked = image.copy()

    # Che vùng timestamp theo tỷ lệ ảnh
    if timestamp_region is not None:
        left, top, right, bottom = timestamp_region

        x0 = int(left * width)
        y0 = int(top * height)
        x1 = int(right * width)
        y1 = int(bottom * height)

        masked[y0:y1, x0:x1] = 0

    # Phóng ảnh để xử lý các chi tiết nhỏ
    size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )

    color = cv2.resize(
        masked,
        size,
        interpolation=cv2.INTER_CUBIC,
    )

    gray = cv2.cvtColor(
        color,
        cv2.COLOR_BGR2GRAY,
    )

    # Giảm nhiễu, giữ biên tốt hơn Gaussian ở cấu hình này
    denoised = cv2.bilateralFilter(
        gray,
        5,
        35,
        35,
    )

    # Tăng tương phản cục bộ
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced = clahe.apply(denoised)

    # Hệ số thực tế sau khi làm tròn kích thước
    scales = (
        color.shape[1] / width,
        color.shape[0] / height,
    )

    debug = {
        "timestamp_masked": masked,
        "resized": color,
        "gray": gray,
        "denoised": denoised,
        "enhanced": enhanced,
    }

    return color, enhanced, scales, debug

#################################################################################

def make_masks(color, enhanced):
    """
        Tạo một mặt nạ cạnh và bốn mặt nạ sáng
    """

    # Nhánh cạnh dùng ảnh đã tăng tương phản
    edge_mask, edge_debug = make_edge_mask(enhanced)

    # Nhánh sáng dùng mức sáng trước CLAHE
    brightness = cv2.cvtColor(
        color,
        cv2.COLOR_BGR2GRAY,
    )

    masks, bright_debug = make_bright_masks(brightness)

    # Giữ các mặt nạ độc lập
    masks["edge"] = edge_mask

    debug = {
        **edge_debug,
        **bright_debug,
    }

    return masks, debug
