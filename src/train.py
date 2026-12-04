import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .character_dataset import load_character_dataset
from .svm import train_svm, predict_svm, save_svm
from .augmentation import augment_training_data

from .features import (
    ALPHABET,
    get_hog_config,
    prepare_training_data,
)


def build_model_path(model_path=None):
    """
        Dùng đường dẫn được chỉ định hoặc tạo tên theo thời gian
    """

    if model_path is not None:
        return Path(model_path)

    timestamp = datetime.now(
        ZoneInfo("Asia/Ho_Chi_Minh")
    ).strftime("%Y-%m-%d_%H-%M-%S")

    return Path("models") / f"SVM-OCR-{timestamp}.xml"


def build_parser():
    """
        Khai báo tham số chạy chương trình huấn luyện
    """

    parser = argparse.ArgumentParser(
        description="Huấn luyện OCR ký tự bằng HOG + SVM",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/characters"),
        help="Thư mục chứa train/, validation/ và test/",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Đường dẫn XML đầu ra; mặc định đặt tên theo thời gian",
    )

    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Tham số C của SVM",
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Đánh giá thêm trên tập test",
    )

    return parser


def main():
    args = build_parser().parse_args()

    # 1. Đọc ảnh ký tự và nhãn của tập train
    train_images, train_labels = load_character_dataset(
        args.data / "train",
    )

    # 2. Augmentation dữ liệu train để tăng số lượng ảnh và nhãn
    original_samples = len(train_images)

    train_images, train_labels = augment_training_data(
        train_images,
        train_labels,
)

    # 3. Chuyển ảnh thành ma trận HOG và nhãn số
    X_train, y_train = prepare_training_data(
        train_images,
        train_labels,
    )

    # 4. Huấn luyện SVM
    model = train_svm(
        X_train,
        y_train,
        c=args.c,
    )

    print(f"Số ký tự train: {len(train_labels)}")
    print(f"Số lớp ký tự: {len(set(train_labels))}")
    print(f"Ma trận HOG: {X_train.shape}")
    print(f"C: {args.c}")

    # 5. Đánh giá model trên dữ liệu riêng
    evaluation_splits = ["validation"]

    if args.test:
        evaluation_splits.append("test")

    metrics = {}

    for split_name in evaluation_splits:
        images, labels = load_character_dataset(
            args.data / split_name,
        )

        # Bỏ qua tập chưa có ảnh
        # ---------------------------------------------------------------------
        if not images:
            print(f"{split_name}: chưa có ảnh, bỏ qua")
            continue
        # ---------------------------------------------------------------------

        X, y = prepare_training_data(images, labels)
        predictions = predict_svm(model, X)

        accuracy = float((predictions == y).mean())

        metrics[split_name] = {
            "samples": len(labels),
            "accuracy": accuracy,
        }

        print(
            f"{split_name}: {len(labels)} ký tự, "
            f"accuracy = {accuracy:.2%}"
        )

    # 6. Lưu model và cấu hình cần dùng khi nhận dạng
    metadata = {
        "format": "hog_svm_ocr",
        "version": 1,
        "alphabet": ALPHABET,
        "hog": get_hog_config(),
        "trained_at": datetime.now(
            ZoneInfo("Asia/Ho_Chi_Minh")
        ).isoformat(),
        "svm": {
            "kernel": "linear",
            "c": args.c,
        },
        "train_samples": len(train_labels),
        "trained_characters": sorted(set(train_labels)),
        "metrics": metrics,
    }

    model_path = build_model_path(args.model)

    save_svm(
        model,
        model_path,
        metadata=metadata,
    )

    print(f"Đã lưu model: {model_path}")


if __name__ == "__main__":
    main()