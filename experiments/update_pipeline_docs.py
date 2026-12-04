"""Tạo lại hình và ba tài liệu ngắn theo pipeline hiện tại.

    pixi run python -B experiments/update_pipeline_docs.py

Chỉ ghi Markdown và outputs/current_pipeline/. Không sửa source, dataset,
không train lại hoặc ghi đè model. Model mặc định: XML mới nhất trong models/.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/plate-flow-matplotlib")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.preprocessing import prepare_detection_image, make_masks
from src.detect import detect_plate, find_candidates, choose_candidate, draw_candidates
from src.geometry import order_corners, rectify_plate
from src.segment import threshold_plate, clear_outer_border, normalize_character, CHAR_SIZE
from src.dataset import load_dataset
from src.split_dataset import split_dataset
from src.character_dataset import load_character_dataset
from src.augmentation import augment_character, augment_training_data
from src.features import HOG, ALPHABET, ID_TO_CHAR, extract_features, prepare_training_data, get_hog_config
from src.ocr import load_ocr_model
from src.svm import predict_svm, train_svm
from src.pipeline import PlatePipeline

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
COLORS = {"train": "#277da1", "validation": "#f8961e", "test": "#9b5de5"}
SOURCE_PATHS = sorted((REPO / "src").glob("*.py")) + [REPO / "gui/main.py"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def show(ax, image, title):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save(fig, output, name):
    fig.savefig(output / name, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def trace_hog(image):
    """Theo dõi block để vẽ L2-Hys; đối chiếu với OpenCV đang cài."""
    votes, bins = HOG.computeGradient(image, None, None)
    yy, xx = np.mgrid[:16, :16]
    gaussian = np.exp(-((xx - 8)**2 + (yy - 8)**2) / (2 * HOG.getWinSigma()**2))
    raw, first, clipped, final = [], [], [], []
    for bx in range(3):
        for by in range(5):
            hist = np.zeros((2, 2, 9))
            for py in range(16):
                for px in range(16):
                    sx, sy = (px + .5) / 8 - .5, (py + .5) / 8 - .5
                    for cx in range(2):
                        for cy in range(2):
                            weight = max(0, 1 - abs(sx - cx)) * max(0, 1 - abs(sy - cy)) * gaussian[py, px]
                            for k in range(2):
                                iy, ix = by * 8 + py, bx * 8 + px
                                hist[cx, cy, bins[iy, ix, k]] += weight * votes[iy, ix, k]
            h = hist.ravel()
            a = h / (np.linalg.norm(h) + 36 * .1)
            b = np.minimum(a, HOG.L2HysThreshold)
            z = b / (np.linalg.norm(b) + 1e-3)
            raw.append(h); first.append(a); clipped.append(b); final.append(z)
    reference = HOG.compute(image).reshape(15, 36)
    error = float(np.max(np.abs(np.asarray(final) - reference)))
    assert np.allclose(final, reference, atol=2e-6)
    return dict(raw=np.asarray(raw), first=np.asarray(first), clipped=np.asarray(clipped),
                final=np.asarray(final), reference=reference, error=error, votes=votes, bins=bins)


def detection_figures(image, output):
    color, enhanced, scales, debug = prepare_detection_image(image)
    masks, mask_debug = make_masks(color, enhanced)
    candidates = find_candidates(masks, color, enhanced)
    chosen = choose_candidate(candidates, image, scales, line_count=2)
    result = detect_plate(image, line_count=2)
    assert chosen is not None and result["segmentation"] is not None
    assert np.array_equal(chosen["plate"], result["plate"])

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for ax, array, title in zip(axes, [image, debug["timestamp_masked"], color, enhanced],
                               ["Ảnh nguồn", "Che timestamp theo vùng camera", "Phóng 2 lần", "Bilateral → CLAHE"]):
        show(ax, array, title)
    save(fig, output, "detect_01_preprocess.png")

    fig, axes = plt.subplots(1, 5, figsize=(15, 4), constrained_layout=True)
    for ax, (name, mask) in zip(axes, masks.items()):
        show(ax, mask, name)
    fig.suptitle("5 nguồn ứng viên riêng biệt; tìm contour trên từng mask", fontsize=13)
    save(fig, output, "detect_02_masks.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    show(axes[0], draw_candidates(color, candidates), f"{len(candidates)} ứng viên sau lọc và bỏ trùng\nBBox ở ảnh phóng lớn")
    axes[1].barh([f"{i+1}. {c['source']}" for i, c in enumerate(candidates)],
                 [c["score"] for c in candidates], color="#277da1")
    axes[1].invert_yaxis(); axes[1].set_xlabel("Điểm sơ bộ, không phải xác suất")
    axes[1].set_title("Xếp hạng trước khi segment thử")
    save(fig, output, "detect_03_candidates.png")

    records, attempts = [], []
    for i, candidate in enumerate(candidates[:20], 1):
        corners = candidate["corners"] / np.asarray(scales, np.float32)
        corners[:, 0] = np.clip(corners[:, 0], 0, image.shape[1] - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, image.shape[0] - 1)
        plate = rectify_plate(image, corners)
        # Gọi lại đúng bước lựa chọn để lấy ảnh segmentation của từng ứng viên.
        from src.segment import segment_chars
        seg = segment_chars(plate, line_count=2)
        counts = [sum(c["line"] == line for c in seg["characters"]) for line in [0, 1]]
        valid = 3 <= counts[0] <= 4 and 4 <= counts[1] <= 5
        records.append(dict(index=i, source=candidate["source"], score=candidate["score"],
                            top=counts[0], bottom=counts[1], valid_layout=valid))
        attempts.append((candidate, plate, seg, counts, valid))
    selected = next(a for a in attempts if a[0]["source"] == chosen["source"] and np.array_equal(a[1], chosen["plate"]))
    other = next((a for a in attempts if not a[4]), attempts[-1])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for row, attempt in enumerate([selected, other]):
        candidate, plate, seg, counts, valid = attempt
        show(axes[row, 0], plate, f"{candidate['source']}: {counts[0]} + {counts[1]} vùng ký tự")
        show(axes[row, 1], seg["debug"]["segmented_plate"], "Giữ: bố cục hợp lệ" if valid else "Loại: bố cục không hợp lệ")
    save(fig, output, "detect_04_layout.png")

    points = order_corners(chosen["corners"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), constrained_layout=True)
    show(axes[0], image, "Bốn góc đã chia scales → ảnh nguồn")
    for (x, y), name in zip(points, ["TL", "TR", "BR", "BL"]):
        axes[0].plot(x, y, "yo", ms=4)
        axes[0].annotate(name, (x, y), xytext=(4, 4), textcoords="offset points", color="yellow", fontsize=9)
    show(axes[1], result["debug"]["raw_plate"], "BBox: cắt thẳng, còn độ nghiêng")
    show(axes[2], result["plate"], f"Warp perspective\n{result['plate'].shape[1]} × {result['plate'].shape[0]} pixel")
    save(fig, output, "detect_05_geometry.png")

    cases = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for column, name in enumerate(["0002_02554_b", "011", "08"]):
        sample_image = cv2.imread(str(REPO / f"data/images/{name}.jpg"))
        detected = detect_plate(sample_image)
        show(axes[0, column], detected["debug"].get("detection", sample_image), name)
        if detected["plate"] is not None:
            seg = detected["segmentation"]
            counts = [sum(c["line"] == i for c in seg["characters"]) for i in [0, 1]]
            show(axes[1, column], detected["plate"], f"{counts[0]} + {counts[1]} crop")
        else:
            axes[1, column].axis("off")
        cases.append(dict(sample_id=name, bbox=detected["bbox"], found=detected["plate"] is not None))
    save(fig, output, "detect_06_examples.png")
    write_csv(output / "candidate_layouts.csv", records)
    return result, dict(scales=list(scales), candidates=len(candidates), chosen_source=chosen["source"],
                        score=chosen["score"], bbox=result["bbox"], corners=points.tolist(),
                        plate_shape=list(result["plate"].shape), candidates_layout=records, cases=cases)


def segmentation_figures(detection, output):
    plate = detection["plate"]
    seg = detection["segmentation"]
    binary, debug = threshold_plate(plate)
    cleaned, border_debug = clear_outer_border(binary)
    assert np.array_equal(cleaned, seg["debug"]["plate_border_cleaned"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    for ax, image, title in zip(axes, [plate, debug["plate_blurred"], binary],
                               ["Biển đã nắn", "Xám → Gaussian 3×3", "Adaptive Gaussian: block 21, C=7"]):
        show(ax, image, title)
    save(fig, output, "segment_01_threshold.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    for ax, key, title in zip(axes, ["plate_margin_cleaned", "plate_border_removed", "plate_border_cleaned"],
                              ["Xóa dải mép 2.5%", "Thành phần chạm mép bị loại", "Ảnh đưa vào chia dòng"]):
        show(ax, border_debug[key], title)
    save(fig, output, "segment_02_border.png")

    projection = (cleaned > 0).sum(axis=1).astype(float)
    smoothed = np.convolve(projection, np.ones(5)/5, mode="same")
    cut = seg["line_regions"][0][1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    show(axes[0], cleaned, f"Chia tại hàng y={cut}")
    axes[0].axhline(cut - .5, color="#ef476f", lw=2)
    y = np.arange(len(projection))
    axes[1].plot(projection, y, color="gray", alpha=.5, label="Số pixel trắng")
    axes[1].plot(smoothed, y, color="#277da1", label="Trung bình 5 hàng")
    axes[1].axhspan(int(.35*len(y)), int(.65*len(y)), color="#f9c74f", alpha=.2, label="Vùng tìm 35–65%")
    axes[1].axhline(cut, color="#ef476f", ls="--")
    axes[1].invert_yaxis(); axes[1].set_xlabel("Pixel foreground/hàng"); axes[1].set_ylabel("Hàng y"); axes[1].legend(fontsize=8)
    save(fig, output, "segment_03_projection.png")

    rng = np.random.default_rng(42)
    colored = np.zeros((*cleaned.shape, 3), np.uint8)
    component_counts = []
    for start, end in seg["line_regions"]:
        count, labels, _, _ = cv2.connectedComponentsWithStats(cleaned[start:end], connectivity=8)
        palette = rng.integers(60, 255, size=(count, 3), dtype=np.uint8)
        palette[0] = 0
        colored[start:end] = palette[labels]
        component_counts.append(count-1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    show(axes[0], colored, f"Connected components theo từng dòng\nForeground: {component_counts}")
    show(axes[1], seg["debug"]["segmented_plate"], f"Sau lọc: {len(seg['characters'])} vùng ký tự")
    save(fig, output, "segment_04_components.png")

    indices = [0, 3, 4]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    records = []
    for column, index in enumerate(indices):
        c = seg["characters"][index]
        raw, normalized = c["raw_image"], c["image"]
        assert np.array_equal(normalize_character(raw), normalized)
        show(axes[0, column], raw, f"Crop {index+1}: {raw.shape[1]} × {raw.shape[0]}")
        show(axes[1, column], normalized, "Giữ tỷ lệ, căn giữa trên 32 × 48")
        axes[1, column].add_patch(Rectangle((1.5, 1.5), 28, 44, fill=False, ec="#f8961e", lw=1.5))
        records.append(dict(index=index, raw_shape=list(raw.shape), normalized_shape=list(normalized.shape)))
    save(fig, output, "segment_05_normalization.png")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True)
    counts = []
    for line, ax in enumerate(axes):
        images = [c["image"] for c in seg["characters"] if c["line"] == line]
        counts.append(len(images))
        show(ax, np.hstack(images), f"Dòng {line+1}: {len(images)} crop, trái → phải")
    save(fig, output, "segment_06_reading_order.png")
    return dict(plate_shape=list(plate.shape), margin=max(2, round(min(binary.shape)*.025)),
                cut=cut, regions=seg["line_regions"], counts=counts, component_counts=component_counts,
                removed_pixels=int(np.count_nonzero(border_debug["plate_border_removed"])), normalized_examples=records)


def hog_figures(detection, sets, model, output, summary):
    seg = detection["segmentation"]
    glyph = seg["characters"][0]["image"]
    variants = augment_character(glyph)
    assert len(variants) == 7
    fig, axes = plt.subplots(1, 7, figsize=(14, 4), constrained_layout=True)
    for ax, image, title in zip(axes, variants, ["Gốc", "Trái 1px", "Phải 1px", "Lên 1px", "Xuống 1px", "Dày nét 2×2", "Mỏng nét 2×2"]):
        show(ax, image, title)
    fig.suptitle("Augmentation chỉ trên TRAIN: mọi biến thể giữ cùng nhãn", fontsize=13)
    save(fig, output, "hog_02_augmentation.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    names = list(COLORS)
    bars = axes[0].bar(names, [summary[n]["source_images"] for n in names], color=list(COLORS.values()))
    axes[0].bar_label(bars); axes[0].set_title("Chia ảnh nguồn theo nhóm biển số")
    axes[0].set_ylim(0, max(summary[n]["source_images"] for n in names)*1.2)
    bars = axes[1].bar(names, [len(sets[n]["labels"]) for n in names], color=list(COLORS.values()))
    axes[1].bar_label(bars); axes[1].set_title("Crop gốc đang lưu, chưa augmentation")
    axes[1].set_ylim(0, max(len(sets[n]["labels"]) for n in names)*1.2)
    save(fig, output, "hog_01_dataset.png")

    trace = trace_hog(glyph)
    gx = cv2.Sobel(glyph, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(glyph, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180
    assert np.allclose(trace["votes"].sum(axis=2), magnitude, atol=1e-4)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    show(axes[0,0], glyph, "Ảnh ký tự 32 × 48")
    for ax, values, title, cmap in [(axes[0,1], magnitude, "Độ lớn gradient", "magma"),
                                  (axes[0,2], np.ma.masked_where(magnitude==0,angle), "Hướng unsigned [0°,180°)", "hsv")]:
        im = ax.imshow(values, cmap=cmap); ax.set_title(title); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=.7)
    show(axes[1,0], glyph, "Cell 8×8; block 16×16; stride 8")
    for x in np.arange(-.5, 33, 8): axes[1,0].axvline(x, color="#f8961e", lw=.8)
    for y in np.arange(-.5, 49, 8): axes[1,0].axhline(y, color="#f8961e", lw=.8)
    axes[1,0].add_patch(Rectangle((-.5,-.5),16,16,fill=False,ec="cyan",lw=2))
    hist = np.zeros(9)
    np.add.at(hist, trace["bins"].ravel(), trace["votes"].ravel())
    axes[1,1].bar(np.arange(9), hist, color="#277da1")
    axes[1,1].set_xticks(np.arange(9), [str(10+20*k) for k in range(9)])
    axes[1,1].set_xlabel("Tâm bin (độ)"); axes[1,1].set_title("Gộp phiếu toàn crop để nhìn hướng\nChỉ minh họa, chưa phải descriptor cuối", fontsize=9)
    im = axes[1,2].imshow(trace["reference"], cmap="magma", aspect="auto")
    axes[1,2].set_title("HOG thật: 15 block × 36 = 540")
    axes[1,2].set_xlabel("Hệ số/block"); axes[1,2].set_ylabel("Block"); fig.colorbar(im, ax=axes[1,2], shrink=.7)
    save(fig, output, "hog_03_descriptor.png")

    block = int(np.argmax(trace["raw"].sum(axis=1)))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), constrained_layout=True)
    for ax, key, title in zip(axes, ["raw", "first", "clipped", "final"], ["Histogram thô", "Chuẩn hóa", "Chặn 0.2", "Chuẩn hóa lại"]):
        ax.bar(np.arange(36), trace[key][block], color="#277da1")
        ax.set_title(title); ax.set_xlabel("36 hệ số của một block")
        if key != "raw": ax.axhline(.2, color="#ef476f", ls="--", lw=1)
    save(fig, output, "hog_04_normalization.png")

    images = [c["image"] for c in seg["characters"]]
    example_labels = list((REPO/"data/labels/0002_02554_b.txt").read_text().strip())
    assert len(images) == len(example_labels)
    augmented_images, augmented_labels = augment_training_data(images, example_labels)
    X, y = prepare_training_data(augmented_images, augmented_labels)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios":[14,1]}, constrained_layout=True)
    axes[0].imshow(X, cmap="magma", aspect="auto")
    axes[0].set_title(f"Ví dụ 9 crop × 7 biến thể → X {X.shape}")
    axes[0].set_xlabel("540 đặc trưng"); axes[0].set_ylabel("Mẫu ký tự")
    axes[1].imshow(y[:,None], cmap="tab20", aspect="auto")
    axes[1].set_title("y\nint32"); axes[1].set_xticks([]); axes[1].set_yticks([])
    save(fig, output, "hog_05_matrix.png")

    # Ví dụ hình học 2D độc lập; model OCR vẫn có 540 chiều.
    toy = np.float32([[-2,-1],[-1.7,1],[-1,.2],[-.5,1.3],[.3,-.5], [2,1],[1.7,-1],[1,-.2],[.5,-1.3],[-.3,.5]])
    toy_model = train_svm(toy, np.int32([0]*5+[1]*5), c=model.getC())
    rho, alpha, indices = toy_model.getDecisionFunction(0)
    w = alpha.ravel() @ toy_model.getSupportVectors()[indices.ravel()]
    xx, yy = np.meshgrid(np.linspace(-3,3,200),np.linspace(-2,2,160))
    values=(np.c_[xx.ravel(),yy.ravel()]@w-rho).reshape(xx.shape)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].contourf(xx, yy, values, levels=[-1e6,0,1e6], colors=["#ffe5e5","#dbeafe"])
    axes[0].contour(xx, yy, values, levels=[-1,0,1], colors=["gray","black","gray"], linestyles=["--","-","--"])
    axes[0].scatter(toy[:,0],toy[:,1],c=[0]*5+[1]*5,cmap="coolwarm",edgecolors="black")
    support=toy_model.getUncompressedSupportVectors()
    axes[0].scatter(support[:,0],support[:,1],s=150,facecolors="none",edgecolors="#f8961e")
    axes[0].set_title("Ví dụ SVM 2D: biên và margin\nVòng cam: support vector")
    axes[0].set_xlabel("Đặc trưng giả lập x₁"); axes[0].set_ylabel("Đặc trưng giả lập x₂")
    z=np.linspace(-2,3,300)
    axes[1].plot(z,np.maximum(0,1-z),lw=2,color="#277da1")
    axes[1].axvline(1,color="gray",ls="--")
    axes[1].set_title("Hinge loss"); axes[1].set_xlabel("z = nhãn có dấu × f(x)")
    axes[1].set_ylabel("max(0, 1 − z)")
    save(fig, output, "hog_06_svm.png")

    fig, axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,key,title in zip(axes,["crop_accuracy","plate_accuracy"],["Accuracy trên crop gốc đang lưu","Đúng toàn biển trên mọi ảnh nguồn"]):
        values=[100*summary[name][key] for name in COLORS]
        bars=ax.bar(list(COLORS),values,color=list(COLORS.values()))
        ax.bar_label(bars,labels=[f"{v:.1f}%" for v in values]);ax.set_ylim(0,112);ax.set_title(title);ax.set_ylabel("%")
    save(fig,output,"hog_07_evaluation.png")

    example=PlatePipeline(summary["model_path"]).process(cv2.imread(str(REPO/"data/images/08.jpg")))
    # Chỉ dựng cách trình bày từ nhãn dự đoán, không sửa chữ hoặc số.
    lines=["".join(c["label"] for c in example["characters"] if c["line"]==i) for i in [0,1]]
    display=(lines[0][:2]+"-"+lines[0][2:]+"\n"+(lines[1][:3]+"."+lines[1][3:] if len(lines[1])==5 else lines[1]))
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    show(axes[0],example["plate"],"Ảnh biển đã nắn: 08.jpg")
    show(axes[1],np.hstack([c["image"] for c in example["characters"]]),"Crop → HOG → mã lớp")
    axes[2].axis("off")
    axes[2].text(.5,.7,display,ha="center",va="center",fontsize=27,weight="bold")
    axes[2].text(.5,.25,"Chuỗi OCR gốc: "+example["text"],ha="center",fontsize=10)
    save(fig,output,"hog_08_inference.png")
    return dict(trace_max_error=trace["error"], example_matrix_shape=list(X.shape),
                example_inference=dict(text=example["text"],display_text=display),
                compressed_support_vectors=int(len(model.getSupportVectors())))


def render_docs(output, report):
    # Nội dung ngắn được giữ trong module riêng để phần vẽ hình dễ đọc.
    from pipeline_doc_text import write_documents
    write_documents(REPO, output, report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=None)
    args=parser.parse_args()
    model_path=args.model or max((REPO/"models").glob("*.xml"),key=lambda p:p.name)
    model_path=model_path.resolve()
    output=REPO/"outputs/current_pipeline"
    output.mkdir(parents=True,exist_ok=True)
    source_hashes={str(p.relative_to(REPO)):sha(p) for p in SOURCE_PATHS}
    model_hash=sha(model_path)
    data_paths=sorted((REPO/"data/images").glob("*"))+sorted((REPO/"data/labels").glob("*"))+sorted((REPO/"data/characters").glob("*/*/*.png"))
    data_hashes={str(p.relative_to(REPO)):sha(p) for p in data_paths if p.is_file()}
    model,metadata=load_ocr_model(model_path)
    samples=load_dataset(REPO/"data")
    splits=split_dataset(samples,seed=42)
    pipeline=PlatePipeline(model_path)
    sets={}; summary={"model_path":str(model_path)}; predictions=[]
    for name,ss in splits.items():
        images,labels=load_character_dataset(REPO/"data/characters"/name)
        X,y=prepare_training_data(images,labels)
        pred=predict_svm(model,X)
        data=dict(images=images,labels=labels,X=X,y=y)
        sets[name]=data
        exact=0; statuses=Counter()
        for sample in ss:
            result=pipeline.process(cv2.imread(str(sample.image_path)))
            exact+=result["text"]==sample.text
            statuses[result["status"]]+=1
            predictions.append(dict(split=name,sample_id=sample.sample_id,label=sample.text,
                                    prediction=result["text"],status=result["status"],characters=len(result["characters"])))
        summary[name]=dict(source_images=len(ss),groups=len({s.text for s in ss}),
                           original_crops=len(images),classes=len(set(labels)),
                           crop_correct=int(np.sum(pred==y)),crop_accuracy=float(np.mean(pred==y)),
                           plate_correct=int(exact),plate_accuracy=exact/len(ss),statuses=dict(statuses))
        print(name,json.dumps(summary[name],ensure_ascii=False),flush=True)
    augmented_images,augmented_labels=augment_training_data(sets["train"]["images"],sets["train"]["labels"])
    augmented_X,augmented_y=prepare_training_data(augmented_images,augmented_labels)
    assert augmented_X.shape==(len(augmented_images),540) and np.isfinite(augmented_X).all()
    image=cv2.imread(str(REPO/"data/images/0002_02554_b.jpg"))
    original=image.copy()
    detection,detector_info=detection_figures(image,output)
    segment_info=segmentation_figures(detection,output)
    hog_info=hog_figures(detection,sets,model,output,summary)
    assert np.array_equal(image,original)
    assert source_hashes=={name:sha(REPO/name) for name in source_hashes}
    assert data_hashes=={name:sha(REPO/name) for name in data_hashes}
    assert model_hash==sha(model_path)
    report=dict(date="2026-12-04",opencv=cv2.__version__,source_sha256=source_hashes,
                data_sha256=data_hashes,model=str(model_path.relative_to(REPO)),model_sha256=model_hash,
                model_metadata=metadata,hog_config=get_hog_config(),model_C=model.getC(),
                term_criteria=list(model.getTermCriteria()),summary={k:v for k,v in summary.items() if k!="model_path"},
                augmented_train_samples=len(augmented_images),augmented_X_shape=list(augmented_X.shape),
                detector=detector_info,segmentation=segment_info,hog=hog_info,
                checks=dict(source_unchanged=True,data_unchanged=True,model_unchanged=True))
    (output/"measurements.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_csv(output/"plate_predictions.csv",predictions)
    render_docs(output,report)
    paths=sorted(output.glob("detect_*.png"))+sorted(output.glob("segment_*.png"))+sorted(output.glob("hog_*.png"))
    assert len(paths)==20
    with zipfile.ZipFile(output/"pipeline_docs.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ["DETECT-PLATE.md","SEGMENT-CHARS.md","HOG-SVM.md"]:
            archive.write(REPO/name,arcname=name)
        for path in paths+[output/"measurements.json",output/"plate_predictions.csv",output/"candidate_layouts.csv"]:
            archive.write(path,arcname=str(path.relative_to(REPO)))
    print(json.dumps(dict(figures=len(paths),model=report["model"],unchanged=report["checks"]),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
