import re
import cv2
import numpy as np

from .segment import CHAR_SIZE

PLATE_PATTERN = re.compile(r"[0-9]{2}[A-Z][A-Z0-9]?[0-9]{4,5}")
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_ID = {
    char: index
    for index, char in enumerate(ALPHABET)
}

ID_TO_CHAR = {
    index: char
    for index, char in enumerate(ALPHABET)
}

HOG_BLOCK = (16, 16)
HOG_STRIDE = (8, 8)
HOG_CELL = (8, 8)
HOG_BINS = 9


HOG = cv2.HOGDescriptor(
    _winSize=CHAR_SIZE,
    _blockSize=HOG_BLOCK,
    _blockStride=HOG_STRIDE,
    _cellSize=HOG_CELL,
    _nbins=HOG_BINS,
    _gammaCorrection=False,
    _signedGradient=False,
)

def extract_hog(image):
    """
        Chuyển ảnh ký tự chuẩn hóa thành vector HOG float32
    """

    # Kiểm tra kích thước ảnh đầu vào
    # ---------------------------------------------------------------------
    expected_shape = (CHAR_SIZE[1], CHAR_SIZE[0])

    if image is None or image.shape != expected_shape:
        raise ValueError(
            f"Ảnh ký tự phải có shape {expected_shape}"
        )

    if image.dtype != np.uint8:
        raise ValueError("Ảnh ký tự phải có kiểu uint8")
    # ---------------------------------------------------------------------

    features = HOG.compute(image)

    return features.reshape(-1).astype(np.float32)

#################################################################################

def extract_features(images):
    """
        Trích HOG cho nhiều ảnh, mỗi hàng là một mẫu ký tự
    """

    vectors = [
        extract_hog(image)
        for image in images
    ]

    # Xử lý danh sách ảnh rỗng
    # ---------------------------------------------------------------------
    if not vectors:
        return np.empty(
            (0, HOG.getDescriptorSize()),
            dtype=np.float32,
        )
    # ---------------------------------------------------------------------

    return np.stack(vectors, axis=0)

#################################################################################

def encode_labels(labels):
    """
        Chuyển các nhãn ký tự thành vector số nguyên
        Ví dụ: labels = ["5", "9", "V", "1", "0", "7", "4", "7", "3"]
                    --> [5, 9, 31, 1, 0, 7, 4, 7, 3]
    """

    encoded = []

    for label in labels:
        
        # Kiểm tra ký tự trong bảng ánh xạ
        # ---------------------------------------------------------------------
        if label not in CHAR_TO_ID:
            raise ValueError(
                f"Nhãn ký tự không hợp lệ: {label!r}"
            )
        # ---------------------------------------------------------------------

        encoded.append(CHAR_TO_ID[label])

    return np.asarray(encoded, dtype=np.int32)

#################################################################################

def prepare_training_data(images, labels):
    """
        Tạo ma trận HOG X và vector nhãn y tương ứng
    """

    # Kiểm tra số lượng mẫu
    # ---------------------------------------------------------------------
    if len(images) != len(labels):
        raise ValueError(
            "Số ảnh ký tự phải bằng số nhãn"
        )

    if len(images) == 0:
        raise ValueError(
            "Không có ảnh ký tự để chuẩn bị dữ liệu train"
        )
    # ---------------------------------------------------------------------

    y = encode_labels(labels)
    X = extract_features(images)

    return X, y


#################################################################################

def get_hog_config():
    """
        Thông số cần giữ giống nhau giữa train và nhận dạng
    """

    return {
        "win_size": list(HOG.winSize),
        "block_size": list(HOG.blockSize),
        "block_stride": list(HOG.blockStride),
        "cell_size": list(HOG.cellSize),
        "nbins": HOG.nbins,
        "deriv_aperture": HOG.derivAperture,
        "win_sigma": HOG.winSigma,
        "histogram_norm_type": HOG.histogramNormType,
        "l2_hys_threshold": HOG.L2HysThreshold,
        "gamma_correction": HOG.gammaCorrection,
        "signed_gradient": HOG.signedGradient,
    }