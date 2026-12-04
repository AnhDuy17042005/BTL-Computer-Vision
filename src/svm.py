import cv2
import numpy as np
import json
from pathlib import Path
import tempfile


def train_svm(X, y, c=2.5):
    """
        Huấn luyện SVM tuyến tính từ đặc trưng và nhãn số
    """

    # Chuẩn hóa kiểu và cách bố trí dữ liệu
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32).reshape(-1, 1)

    # Khởi tạo model
    model = cv2.ml.SVM_create()

    # Bài toán phân loại ký tự
    model.setType(cv2.ml.SVM_C_SVC)

    # Dùng kernel tuyến tính
    model.setKernel(cv2.ml.SVM_LINEAR)

    # Mức phạt vi phạm biên
    model.setC(float(c))

    # Mỗi hàng X tương ứng một mẫu
    model.train(X, cv2.ml.ROW_SAMPLE, y)

    return model

#################################################################################

def predict_svm(model, X):
    """
        Dự đoán nhãn số cho một hoặc nhiều vector đặc trưng
    """

    X = np.asarray(X, dtype=np.float32)

    # Một vector được chuyển thành ma trận một hàng
    if X.ndim == 1:
        X = X.reshape(1, -1)

    X = np.ascontiguousarray(X)
    _, predictions = model.predict(X)

    return predictions.reshape(-1).astype(np.int32)


#################################################################################

def save_svm(model, path, metadata=None):
    """
        Lưu SVM và metadata OCR trong cùng một file XML
    """

    # ---------------------------------------------------------------------
    if model is None or not model.isTrained():
        raise ValueError("Không thể lưu model chưa được huấn luyện")
    # ---------------------------------------------------------------------

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_text = json.dumps(metadata or {}, ensure_ascii=False)

    # Ghi vào file tạm trước để không làm hỏng model cũ nếu ghi thất bại.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}_", suffix=".xml", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        model.save(str(temporary_path))
        storage = cv2.FileStorage(str(temporary_path), cv2.FILE_STORAGE_APPEND)

        # ---------------------------------------------------------------------
        if not storage.isOpened():
            raise OSError(f"Không mở được file để lưu metadata: {path}")
        # ---------------------------------------------------------------------

        try:
            storage.write("ocr_metadata", metadata_text)
        finally:
            storage.release()

        # Kiểm tra XML có thể được OpenCV nạp trước khi thay model đích.
        loaded = cv2.ml.SVM_load(str(temporary_path))

        # ---------------------------------------------------------------------
        if not loaded.isTrained() or loaded.getVarCount() != model.getVarCount():
            raise RuntimeError("Model XML vừa lưu không hợp lệ")
        # ---------------------------------------------------------------------

        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


#################################################################################

def load_svm(path):
    """Nạp SVM và metadata từ XML; không cần huấn luyện lại."""

    path = Path(path)

    # ---------------------------------------------------------------------
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy model: {path}")
    # ---------------------------------------------------------------------

    model = cv2.ml.SVM_load(str(path))

    # ---------------------------------------------------------------------
    if not model.isTrained():
        raise ValueError(f"Model chưa được huấn luyện: {path}")
    # ---------------------------------------------------------------------

    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        node = storage.getNode("ocr_metadata")
        metadata = json.loads(node.string()) if not node.empty() else {}
    finally:
        storage.release()

    # ---------------------------------------------------------------------
    if not isinstance(metadata, dict):
        raise ValueError("Metadata của model phải là dictionary")
    # ---------------------------------------------------------------------

    return model, metadata

