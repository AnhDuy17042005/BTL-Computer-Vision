import random


def split_dataset(samples, seed=42):
    """
        Chia các mẫu theo biển số với tỷ lệ gần 70% / 15% / 15%
    """

    # Gom những ảnh có cùng chuỗi biển số
    groups = {}

    for sample in samples:
        groups.setdefault(sample.text, []).append(sample)

    # Sắp xếp trước để kết quả không phụ thuộc thứ tự đầu vào
    plate_texts = sorted(groups)

    # Trộn bằng bộ sinh số ngẫu nhiên riêng
    rng = random.Random(seed)
    rng.shuffle(plate_texts)

    # Tính số nhóm cho từng tập
    group_count = len(plate_texts)

    validation_count = round(group_count * 0.15)
    test_count = round(group_count * 0.15)

    validation_end = validation_count
    test_end = validation_count + test_count

    split_texts = {
        "validation": plate_texts[:validation_end],
        "test": plate_texts[validation_end:test_end],
        "train": plate_texts[test_end:],
    }

    # Đưa các mẫu của từng nhóm vào tập tương ứng
    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for split_name, texts in split_texts.items():
        for text in texts:
            splits[split_name].extend(groups[text])

    return splits