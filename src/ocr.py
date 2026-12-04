from .features import (
    ALPHABET,
    HOG,
    ID_TO_CHAR,
    extract_features,
    get_hog_config,
)
from .svm import load_svm, predict_svm

def load_ocr_model(path):
    """
        Nạp XML OCR và kiểm tra tương thích; dành cho CLI/GUI chọn model
    """

    model, metadata = load_svm(path)

    # ---------------------------------------------------------------------
    if metadata.get("format") != "hog_svm_ocr" or metadata.get("version") != 1:
        raise ValueError("XML không có metadata OCR tương thích")

    if metadata.get("alphabet") != ALPHABET:
        raise ValueError("Bảng ánh xạ nhãn của model không khớp")

    if metadata.get("hog") != get_hog_config():
        raise ValueError("Cấu hình HOG của model không khớp với code hiện tại")

    if model.getVarCount() != HOG.getDescriptorSize():
        raise ValueError("Số đặc trưng của model không khớp với HOG")
    # ---------------------------------------------------------------------

    return model, metadata

##################################################################################

def recognize_characters(model, images):
    """
        Nhận dạng danh sách ảnh ký tự đã chuẩn hóa
    """

    # Chuyển mỗi ảnh thành một hàng đặc trưng HOG
    X = extract_features(images)

    # Dự đoán mã lớp của từng ảnh
    class_ids = predict_svm(model, X)

    # Chuyển mã lớp về ký tự
    labels = [
        ID_TO_CHAR[int(class_id)]
        for class_id in class_ids
    ]

    # Ghép theo thứ tự ảnh đầu vào
    text = "".join(labels)

    return {
        "text": text,
        "labels": labels,
        "class_ids": class_ids.tolist(),
    }