import cv2
import numpy as np

def order_corners(points):
    """
        Sắp góc theo thứ tự:
        trên trái, trên phải, dưới phải, dưới trái.
        Dùng cho khung biển gần nằm ngang
    """

    points = np.asarray(points, dtype=np.float32)

    # Tâm của bốn điểm
    center = points.mean(axis=0)

    # Góc của từng điểm so với tâm
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0],
    )

    # Sắp các điểm theo thứ tự quanh tâm
    ordered = points[np.argsort(angles)]

    # Chọn điểm trên trái làm điểm bắt đầu
    start = np.argmin(ordered.sum(axis=1))

    return np.roll(ordered, -int(start), axis=0)

#################################################################################

def rectify_plate(image, corners):
    """
        Nắn bốn góc trên ảnh nguồn, giữ tỷ lệ và chọn chiều rộng phù hợp
    """
    points = order_corners(corners)
    tl, tr, br, bl = points

    # Ước lượng chiều rộng và chiều cao
    width = max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl),
    )

    height = max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr),
    )

    # Kiểm tra khung suy biến
    # ---------------------------------------------------------------------
    if min(width, height) < 2:
        raise ValueError("Khung biển quá nhỏ để nắn ảnh")
    # ---------------------------------------------------------------------

    # Chuẩn hóa chiều rộng, giữ tỷ lệ khung
    out_w = 320 if width / height > 2.2 else 200
    out_h = max(32, round(out_w * float(height) / float(width)))

    # Bốn góc tương ứng trên ảnh đầu ra
    target = np.asarray([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1],
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(points, target)

    plate = cv2.warpPerspective(
        image,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return plate
