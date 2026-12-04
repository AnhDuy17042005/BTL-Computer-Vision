import cv2
import numpy as np

from .segment import CHAR_SIZE

def augment_character(image):
    """
        Tạo các biến thể nhẹ từ một ảnh ký tự chuẩn hóa
    """

    variants = [image.copy()]

    # Dịch vị trí nét chữ trên canvas 32×48
    for dx, dy in [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]:
        matrix = np.asarray([
            [1, 0, dx],
            [0, 1, dy],
        ], dtype=np.float32)

        shifted = cv2.warpAffine(
            image,
            matrix,
            CHAR_SIZE,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        variants.append(shifted)

    # Thay đổi nhẹ độ dày nét
    kernel = np.ones((2, 2), dtype=np.uint8)

    variants.append(cv2.dilate(image, kernel))
    variants.append(cv2.erode(image, kernel))

    # Bỏ biến thể bị mất hết nét trắng
    return [
        variant
        for variant in variants
        if np.count_nonzero(variant) > 0
    ]

##################################################################################

def augment_training_data(images, labels):
    """
        Tăng số ảnh train và lặp lại nhãn tương ứng
    """

    augmented_images = []
    augmented_labels = []

    for image, label in zip(images, labels):
        variants = augment_character(image)

        augmented_images.extend(variants)

        augmented_labels.extend(
            [label] * len(variants)
        )

    return augmented_images, augmented_labels