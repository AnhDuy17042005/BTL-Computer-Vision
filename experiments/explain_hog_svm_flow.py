"""Tạo ảnh và số liệu giải thích dataset -> HOG -> SVM hiện tại.

Chạy từ thư mục gốc:
    pixi run python -B experiments/explain_hog_svm_flow.py

Chỉ ghi vào outputs/hog_svm_flow; không sửa src/, dataset hoặc model gốc.
Nhãn crop là nhãn tự động đề xuất, chưa được xác nhận thủ công.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/plate-flow-matplotlib")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.dataset import load_dataset
from src.split_dataset import split_dataset
from src.character_dataset import prepare_character_sample, load_character_dataset
from src.detect import detect_plate
from src.segment import segment_chars
from src.ocr import HOG, ALPHABET, ID_TO_CHAR, extract_hog, prepare_training_data, load_ocr_model
from src.svm import train_svm, predict_svm, save_svm

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
COLORS = {"train": "#277da1", "validation": "#f8961e", "test": "#9b5de5"}
SOURCES = ["src/dataset.py", "src/split_dataset.py", "src/character_dataset.py",
           "src/ocr.py", "src/svm.py", "src/train.py", "src/segment.py",
           "src/detect.py", "src/geometry.py", "src/preprocessing.py"]


def show(ax, image, title):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save(fig, output, name):
    fig.savefig(output / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_sets(root):
    sets = {}
    for name in COLORS:
        folder = root / name
        paths = sorted(folder.glob("*/*.png"))
        images, labels = load_character_dataset(folder)
        X, y = prepare_training_data(images, labels)
        assert len(paths) == len(images) == len(y)
        assert X.shape == (len(images), 540) and X.dtype == np.float32
        assert y.dtype == np.int32 and np.isfinite(X).all()
        sets[name] = dict(paths=paths, images=images, labels=labels, X=X, y=y)
    return sets


def hog_trace(image):
    """Theo dõi histogram block, đối chiếu trực tiếp HOG.compute hiện tại.

    Dùng hai phiếu hướng/pixel do OpenCV computeGradient trả về; cộng trọng số
    không gian và Gaussian theo block. Đây là code minh họa, không thay source.
    """
    gradient_votes, angle_bins = HOG.computeGradient(image, None, None)
    raw, first, clipped, normalized = [], [], [], []
    sigma = HOG.getWinSigma()
    yy, xx = np.mgrid[:16, :16]
    gaussian = np.exp(-((xx - 8)**2 + (yy - 8)**2) / (2 * sigma**2))
    # Thứ tự block CPU: x ngoài, y trong; cell cũng x ngoài, y trong.
    for bx in range(3):
        for by in range(5):
            hist = np.zeros((2, 2, 9), dtype=np.float64)
            for py in range(16):
                for px in range(16):
                    cell_x = (px + .5) / 8 - .5
                    cell_y = (py + .5) / 8 - .5
                    for cx in range(2):
                        for cy in range(2):
                            spatial = max(0, 1 - abs(cell_x-cx)) * max(0, 1-abs(cell_y-cy))
                            if spatial == 0:
                                continue
                            iy, ix = by*8+py, bx*8+px
                            for vote in range(2):
                                hist[cx, cy, angle_bins[iy, ix, vote]] += (
                                    gradient_votes[iy, ix, vote] * spatial * gaussian[py, px]
                                )
            vector = hist.ravel()
            stage1 = vector / (np.linalg.norm(vector) + 36 * .1)
            stage2 = np.minimum(stage1, HOG.L2HysThreshold)
            stage3 = stage2 / (np.linalg.norm(stage2) + 1e-3)
            raw.append(vector)
            first.append(stage1)
            clipped.append(stage2)
            normalized.append(stage3)
    normalized = np.asarray(normalized)
    reference = extract_hog(image).reshape(15, 36)
    error = float(np.max(np.abs(normalized-reference)))
    assert np.allclose(normalized, reference, atol=2e-6), error
    return dict(votes=gradient_votes, bins=angle_bins, raw=np.asarray(raw),
                first=np.asarray(first), clipped=np.asarray(clipped),
                normalized=normalized, reference=reference, gaussian=gaussian,
                max_abs_error=error)


def get_model_classes(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    classes = storage.getNode("opencv_ml_svm").getNode("class_labels").mat().reshape(-1)
    storage.release()
    return classes.astype(np.int32)


def ovo_votes(model, X, classes):
    """Khôi phục phiếu one-vs-one và kiểm tra bằng model.predict()."""
    votes = np.zeros((len(X), len(classes)), dtype=np.int32)
    sv = model.getSupportVectors()
    rows = []
    decision_index = 0
    for i in range(len(classes)):
        for j in range(i+1, len(classes)):
            rho, alpha, indices = model.getDecisionFunction(decision_index)
            w = alpha.reshape(-1) @ sv[indices.reshape(-1)]
            values = X @ w - rho
            votes[:, i] += values > 0
            votes[:, j] += values <= 0
            rows.append({"decision_index": decision_index,
                         "class_a": ID_TO_CHAR[int(classes[i])],
                         "class_b": ID_TO_CHAR[int(classes[j])],
                         "rho": float(rho), "value_first_sample": float(values[0])})
            decision_index += 1
    predicted = classes[np.argmax(votes, axis=1)]
    assert np.array_equal(predicted, predict_svm(model, X))
    assert np.all(votes.sum(axis=1) == len(classes)*(len(classes)-1)//2)
    return votes, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO/"data")
    parser.add_argument("--characters", type=Path, default=REPO/"data/characters")
    parser.add_argument("--model", type=Path,
                        default=REPO/"models/SVM-OCR-2026-12-04_16-06-39.xml")
    parser.add_argument("--output", type=Path, default=REPO/"outputs/hog_svm_flow")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    initial_hashes = {name: hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in SOURCES}
    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    samples = load_dataset(args.data)
    splits = split_dataset(samples, seed=42)
    sets = load_sets(args.characters)
    model, metadata = load_ocr_model(args.model)
    classes = get_model_classes(args.model)
    report = dict(opencv=cv2.__version__, numpy=np.__version__, seed=42,
                  source_sha256=initial_hashes, model_sha256=model_hash,
                  model=str(args.model.relative_to(REPO)) if args.model.is_relative_to(REPO) else str(args.model),
                  metadata=metadata, source_count=len(samples),
                  unique_plates=len({s.text for s in samples}), splits={})

    # 01: Tỷ lệ theo nhóm và số ảnh.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, key, title in zip(axes, ["groups", "images"],
                             ["Số nhóm biển số duy nhất", "Số ảnh nguồn"]):
        values = [len({s.text for s in v}) if key == "groups" else len(v) for v in splits.values()]
        bars = ax.bar(list(splits), values, color=list(COLORS.values()))
        ax.bar_label(bars)
        ax.set_ylim(0, max(values)*1.2)
        ax.set_title(title)
        ax.set_ylabel("Số lượng")
    save(fig, output, "01_split_groups_images.png")

    # 02: Ảnh cùng biển không bị chia sang các tập khác nhau.
    group = next([s for s in samples if s.text == text]
                 for text, n in Counter(s.text for s in samples).items() if n > 1)
    assignment = {s.sample_id: name for name, ss in splits.items() for s in ss}
    fig, axes = plt.subplots(1, len(group), figsize=(5*len(group), 4), squeeze=False)
    for ax, sample in zip(axes.flat, group):
        show(ax, cv2.imread(str(sample.image_path)),
             f"{sample.sample_id}\n{sample.text} → {assignment[sample.sample_id]}")
    fig.suptitle("Cùng chuỗi biển số → cùng tập dữ liệu", fontsize=14)
    save(fig, output, "02_group_same_plate.png")

    # Theo dõi toàn bộ ảnh nguồn để giải thích các trạng thái.
    preparation_rows = []
    for name, ss in splits.items():
        for sample in ss:
            prepared = prepare_character_sample(sample)
            preparation_rows.append(dict(split=name, sample_id=sample.sample_id,
                                         text=sample.text, expected=len(sample.text),
                                         extracted=prepared["character_count"], status=prepared["status"]))
    write_csv(output/"preparation.csv", preparation_rows)
    write_csv(output/"source_splits.csv", [dict(sample_id=s.sample_id, text=s.text, split=n)
                                         for n, ss in splits.items() for s in ss])

    sample = next(s for s in samples if s.sample_id == "0003_07398_b")
    image = cv2.imread(str(sample.image_path))
    detection = detect_plate(image)
    segment = segment_chars(detection["plate"])
    example_images = [c["image"] for c in segment["characters"]]
    assert len(example_images) == len(sample.text)
    report["example"] = dict(sample_id=sample.sample_id, text=sample.text,
                             split=assignment[sample.sample_id],
                             character_shapes=[list(i.shape) for i in example_images])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    show(axes[0], image, "Ảnh nguồn + nhãn TXT: " + sample.text)
    show(axes[1], segment["debug"]["segmented_plate"], "Detect → hiệu chỉnh → segment")
    show(axes[2], np.hstack(example_images), "9 crop chuẩn hóa; ghép nhãn theo vị trí")
    save(fig, output, "03_prepare_one_sample.png")
    cv2.imwrite(str(output/"example_plate.png"), detection["plate"])
    for index, crop in enumerate(example_images):
        cv2.imwrite(str(output/f"example_char_{index:02d}.png"), crop)

    # 04: Dòng chảy nguồn -> đề xuất -> crop đã lưu.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, (name, ss) in zip(axes, splits.items()):
        counts = Counter(r["status"] for r in preparation_rows if r["split"] == name)
        values = [len(ss), counts["no_plate"], counts["count_mismatch"], counts["proposed"]]
        bars = ax.bar(["Nguồn", "Không biển", "Lệch số crop", "Giữ lại"], values,
                      color=[COLORS[name], "#ef476f", "#f8961e", "#43aa8b"])
        ax.bar_label(bars)
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(name)
        ax.set_ylim(0, max(values)*1.2)
    save(fig, output, "04_preparation_counts.png")

    fig, axes = plt.subplots(1, 9, figsize=(15, 3), constrained_layout=True)
    for index, (ax, crop, label) in enumerate(zip(axes, example_images, sample.text)):
        show(ax, crop, f"Vị trí {index}\nNhãn: {label}\nID: {ALPHABET.index(label)}")
        ax.text(.5, -.08, f"{assignment[sample.sample_id]}/{label}/\n{sample.sample_id}_{index:02d}.png",
                transform=ax.transAxes, ha="center", va="top", fontsize=7)
    save(fig, output, "05_folder_labels.png")

    fig, ax = plt.subplots(figsize=(16, 4.5), constrained_layout=True)
    positions = np.arange(len(ALPHABET))
    for offset, (name, data) in enumerate(sets.items()):
        counts = Counter(data["labels"])
        ax.bar(positions+(offset-1)*.26, [counts[c] for c in ALPHABET], width=.26,
               label=name, color=COLORS[name])
    ax.set_xticks(positions, list(ALPHABET))
    ax.set_ylabel("Số ảnh ký tự")
    ax.set_title("Phân bố 36 nhãn: chữ số nhiều; nhiều chữ cái rất ít hoặc vắng mặt")
    ax.legend()
    save(fig, output, "06_class_distribution.png")

    # 07: Gradient ảnh ký tự; kiểm tra magnitude với computeGradient.
    glyph = example_images[0]
    gx = cv2.Sobel(glyph, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(glyph, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180
    trace = hog_trace(glyph)
    assert np.allclose(trace["votes"].sum(axis=2), magnitude, atol=1e-4)
    fig, axes = plt.subplots(2, 3, figsize=(11, 8), constrained_layout=True)
    show(axes[0, 0], glyph, "Ảnh ký tự: 5")
    for ax, array, title in [(axes[0,1], gx, "Gx: đổi sáng theo chiều ngang"),
                             (axes[0,2], gy, "Gy: đổi sáng theo chiều dọc")]:
        im = ax.imshow(array, cmap="coolwarm", vmin=-255, vmax=255)
        ax.set_title(title); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=.65)
    im = axes[1,0].imshow(magnitude, cmap="magma")
    axes[1,0].set_title("Độ lớn gradient"); axes[1,0].axis("off"); fig.colorbar(im, ax=axes[1,0], shrink=.65)
    im = axes[1,1].imshow(np.ma.masked_where(magnitude == 0, angle), cmap="hsv", vmin=0, vmax=180)
    axes[1,1].set_title("Hướng gradient unsigned [0°, 180°)"); axes[1,1].axis("off")
    fig.colorbar(im, ax=axes[1,1], shrink=.65, ticks=[0,45,90,135,180])
    show(axes[1,2], glyph, "Mũi tên là hướng pháp tuyến của nét")
    yy, xx = np.mgrid[:48:2, :32:2]
    axes[1,2].quiver(xx, yy, gx[::2,::2], gy[::2,::2], color="#ffb703",
                     angles="xy", scale_units="xy", scale=120, width=.008)
    save(fig, output, "07_hog_gradients.png")
    np.savez(output/"hog_trace.npz", glyph=glyph, gx=gx, gy=gy, magnitude=magnitude,
             angle=angle, **trace)

    # 08: Cell/block/stride và thứ tự vector đã đối chiếu.
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), constrained_layout=True)
    for ax in axes:
        show(ax, glyph, "")
        for x in np.arange(-.5, 33, 8): ax.axvline(x, color="#ffb703", lw=.8)
        for y in np.arange(-.5, 49, 8): ax.axhline(y, color="#ffb703", lw=.8)
    axes[0].set_title("4 × 6 cell; mỗi cell 8 × 8 pixel")
    for bx, by, color in [(0,0,"#ef476f"),(0,1,"#06d6a0"),(1,0,"#00b4d8")]:
        axes[1].add_patch(Rectangle((bx*8-.5,by*8-.5),16,16,fill=False,ec=color,lw=3))
    axes[1].set_title("Block 16 × 16; stride 8 × 8; có chồng lấp")
    for bx in range(3):
        for by in range(5):
            axes[2].text(bx*8+7.5, by*8+7.5, str(bx*5+by), color="cyan", ha="center", fontsize=12,
                         bbox=dict(facecolor="black", alpha=.6, edgecolor="none"))
    axes[2].set_title("15 vị trí block: ID = bx × 5 + by\nThứ tự CPU được kiểm chứng bằng trace")
    save(fig, output, "08_cells_blocks_stride.png")

    # 09: Phiếu hướng từ API thật trên một pixel có hai phiếu khác 0.
    candidates = np.argwhere((trace["votes"][:,:,0]>1) & (trace["votes"][:,:,1]>1))
    py, px = map(int, candidates[len(candidates)//2])
    bins = trace["bins"][py, px]
    weights = trace["votes"][py, px]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    show(axes[0], glyph, f"Pixel (x={px}, y={py}); θ ≈ {angle[py,px]:.2f}°")
    axes[0].plot(px, py, "ro", ms=7, mfc="none", mew=2)
    hist = np.zeros(9); np.add.at(hist, bins, weights)
    bars=axes[1].bar(np.arange(9), hist, color="#277da1")
    axes[1].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[1].set_xticks(np.arange(9), [f"{10+20*k}°" for k in range(9)])
    axes[1].set_ylabel("Trọng số gradient của pixel")
    axes[1].set_title(f"Hai bin {bins.tolist()}, tổng phiếu = {weights.sum():.2f}")
    save(fig, output, "09_orientation_votes.png")
    report["orientation_example"] = dict(x=px, y=py, angle=float(angle[py,px]),
                                           magnitude=float(magnitude[py,px]), bins=bins.tolist(), weights=weights.tolist())

    fig, axes = plt.subplots(6, 4, figsize=(12, 11), constrained_layout=True)
    for cy in range(6):
        for cx in range(4):
            hist = np.zeros(9)
            np.add.at(hist, trace["bins"][cy*8:cy*8+8,cx*8:cx*8+8].ravel(),
                      trace["votes"][cy*8:cy*8+8,cx*8:cx*8+8].ravel())
            ax=axes[cy,cx]; ax.bar(np.arange(9), hist, color="#277da1")
            ax.set_title(f"Cell x={cx}, y={cy}", fontsize=9)
            ax.set_xticks([0,4,8],["10°","90°","170°"]); ax.tick_params(labelsize=7)
    fig.suptitle("24 histogram hướng để hiểu cell — chưa áp dụng trọng số không gian/Gaussian của block", fontsize=12)
    save(fig, output, "10_cell_histograms_teaching.png")

    # 11: Trọng số không gian và Gaussian thật trong block.
    yy, xx = np.mgrid[:16,:16]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, values, title in [(axes[0], trace["gaussian"], "Gaussian theo tâm block; σ = 4"),
                             (axes[1], np.maximum(0,1-abs((xx+.5)/8-.5))*np.maximum(0,1-abs((yy+.5)/8-.5)), "Trọng số cell trên-trái"),
                             (axes[2], trace["raw"].reshape(15,36), "Histogram block thô: 15 × 36")]:
        im=ax.imshow(values, cmap="viridis", aspect="auto"); ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=.75)
    save(fig, output, "11_block_weights_raw_histograms.png")

    block_id = int(np.argmax(trace["raw"].sum(axis=1)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, key, title in zip(axes.flat, ["raw","first","clipped","normalized"],
                              ["Histogram thô", "Chuẩn hóa lần 1", "Chặn tại 0.2", "Chuẩn hóa lần 2 → HOG"]):
        values=trace[key][block_id]
        ax.bar(np.arange(36), values, color="#277da1")
        ax.set_title(f"Block {block_id}: {title}")
        ax.set_xlabel("Chỉ số hệ số trong block (0…35)")
        if key != "raw": ax.axhline(.2, color="#ef476f", ls="--", lw=1)
    save(fig, output, "12_l2_hys_normalization.png")
    report["hog_trace"] = dict(max_abs_error=trace["max_abs_error"], block_id=block_id,
                                final_max=float(trace["reference"].max()), sigma=HOG.getWinSigma(),
                                raw_block=trace["raw"][block_id].tolist(), first=trace["first"][block_id].tolist(),
                                clipped=trace["clipped"][block_id].tolist(), final=trace["normalized"][block_id].tolist())

    fig, axes = plt.subplots(2,1,figsize=(14,6),constrained_layout=True)
    im=axes[0].imshow(trace["reference"],aspect="auto",cmap="magma")
    axes[0].set_xlabel("36 hệ số/block"); axes[0].set_ylabel("15 block")
    axes[0].set_title("HOG.compute thật: reshape thành 15 × 36 chỉ để quan sát")
    fig.colorbar(im,ax=axes[0],shrink=.7)
    axes[1].plot(extract_hog(glyph),lw=.8,color="#277da1")
    axes[1].set_xlabel("Chỉ số đặc trưng (0…539)"); axes[1].set_ylabel("Giá trị HOG")
    for k in range(1,15): axes[1].axvline(k*36,color="gray",lw=.4,alpha=.5)
    axes[1].set_title("Flatten: nối 15 block × 36 = 540 chiều")
    save(fig, output, "13_hog_vector_540.png")

    train=sets["train"]
    fig, axes=plt.subplots(1,2,figsize=(14,7),gridspec_kw={"width_ratios":[15,1]},constrained_layout=True)
    im=axes[0].imshow(train["X"],aspect="auto",cmap="magma")
    axes[0].set_title(f"X_train: {train['X'].shape}, float32; mỗi hàng là một ảnh")
    axes[0].set_xlabel("540 đặc trưng"); axes[0].set_ylabel("Chỉ số mẫu ký tự")
    fig.colorbar(im,ax=axes[0],shrink=.6)
    axes[1].imshow(train["y"][:,None],aspect="auto",cmap="tab20",interpolation="nearest")
    axes[1].set_title("y_train\nint32"); axes[1].set_xticks([]); axes[1].set_yticks([])
    save(fig, output, "14_feature_matrix_labels.png")
    np.save(output/"X_train.npy", train["X"]); np.save(output/"y_train.npy", train["y"])

    fig, axes=plt.subplots(4,6,figsize=(12,9),constrained_layout=True)
    for ax in axes.flat: ax.axis("off")
    for ax,label in zip(axes.flat,sorted(set(train["labels"]))):
        index=train["labels"].index(label)
        show(ax,train["images"][index],f"Nhãn {label} → ID {ALPHABET.index(label)}\n{train['labels'].count(label)} mẫu train")
    fig.suptitle("Một crop đại diện mỗi lớp đã học; nhãn thư mục là nhãn đề xuất",fontsize=13)
    save(fig, output, "15_training_class_gallery.png")

    # 16: Biên 2D có kiểm soát, không phải chiếu model OCR.
    toy=np.array([[-2,-1],[-1.7,1],[-1,.2],[-.5,1.3],[.3,-.5],
                  [2,1],[1.7,-1],[1,-.2],[.5,-1.3],[-.3,.5]],np.float32)
    toy_y=np.array([0]*5+[1]*5,np.int32)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    toy_results=[]
    grid_x,grid_y=np.meshgrid(np.linspace(-3,3,200),np.linspace(-2,2,160))
    grid=np.c_[grid_x.ravel(),grid_y.ravel()].astype(np.float32)
    for ax,c in zip(axes,[.01,1,100]):
        toy_model=train_svm(toy,toy_y,c=c)
        rho,alpha,idx=toy_model.getDecisionFunction(0)
        w=alpha.ravel() @ toy_model.getSupportVectors()[idx.ravel()]
        values=(grid@w-rho).reshape(grid_x.shape)
        ax.contourf(grid_x,grid_y,values,levels=[-1e6,0,1e6],colors=["#ffe5e5","#dbeafe"],alpha=.7)
        ax.contour(grid_x,grid_y,values,levels=[-1,0,1],colors=["gray","black","gray"],linestyles=["--","-","--"])
        ax.scatter(toy[:,0],toy[:,1],c=toy_y,cmap="coolwarm",s=65,edgecolors="black")
        support=toy_model.getUncompressedSupportVectors()
        if support is not None:
            ax.scatter(support[:,0],support[:,1],s=170,facecolors="none",edgecolors="#f8961e",lw=1.5)
        ax.set_title(f"Ví dụ tổng hợp: C={c:g}\nĐộ rộng margin = {2/np.linalg.norm(w):.2f}")
        ax.set_xlabel("Đặc trưng giả lập x₁"); ax.set_ylabel("Đặc trưng giả lập x₂")
        if c == .01:
            ax.text(.5,.02,"Hai đường f = ±1 ở ngoài khung hình",transform=ax.transAxes,
                    ha="center",fontsize=8,bbox=dict(facecolor="white",alpha=.8,edgecolor="none"))
        toy_results.append(dict(c=c,w=w.tolist(),rho=float(rho),margin=float(2/np.linalg.norm(w))))
    save(fig, output, "16_svm_margin_synthetic.png")
    report["toy_svm"]=toy_results

    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    z=np.linspace(-2,3,300)
    ax.plot(z,np.maximum(0,1-z),lw=3,color="#277da1")
    for x,title in [(-1,"Sai phía"),(.5,"Đúng phía, trong margin"),(1.8,"Đúng phía, ngoài margin")]:
        ax.scatter(x,max(0,1-x),s=55,color="#ef476f")
        ax.annotate(title,(x,max(0,1-x)),xytext=(0,18),textcoords="offset points",ha="center",fontsize=9)
    ax.axvline(0,ls=":",c="gray"); ax.axvline(1,ls="--",c="gray")
    ax.set_xlabel("Biên có dấu z = tᵢ f(xᵢ)"); ax.set_ylabel("Hinge loss: max(0, 1 − z)")
    ax.set_title("C phạt vi phạm margin; không chỉ phạt mẫu phân loại sai")
    save(fig, output, "17_hinge_loss.png")

    # 18: One-vs-one model thật, 22 lớp -> 231 bộ phân biệt.
    votes,decisions=ovo_votes(model,train["X"],classes)
    write_csv(output/"ovo_decisions_first_sample.csv",decisions)
    fig,ax=plt.subplots(figsize=(13,4),constrained_layout=True)
    bars=ax.bar([ID_TO_CHAR[int(c)] for c in classes],votes[0],color="#277da1")
    ax.bar_label(bars,fontsize=8)
    ax.set_title(f"Phiếu one-vs-one cho {train['paths'][0].name}; nhãn nguồn {train['labels'][0]}\n"
                 f"22 lớp → 231 quyết định; dự đoán {ID_TO_CHAR[int(predict_svm(model,train['X'][:1])[0])]}")
    ax.set_ylabel("Số trận thắng (tối đa 21/lớp)"); ax.set_xlabel("Lớp ký tự")
    save(fig, output, "18_multiclass_votes.png")
    report["svm"]=dict(c=model.getC(),variables=model.getVarCount(),
                        class_ids=classes.tolist(),decision_functions=len(decisions),
                        compressed_sv_shape=list(model.getSupportVectors().shape),
                        uncompressed_sv_shape=list(model.getUncompressedSupportVectors().shape),
                        term_criteria=list(model.getTermCriteria()),ovo_matches_predict=True)

    # 19-21: Confusion matrix, lỗi và số liệu từ model đã có.
    prediction_rows=[]
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
    matrices={}
    for name,data in sets.items():
        predicted=predict_svm(model,data["X"])
        data["predicted"]=predicted
        correct=int(np.sum(predicted==data["y"]))
        status=Counter(r["status"] for r in preparation_rows if r["split"]==name)
        report["splits"][name]=dict(source_images=len(splits[name]),
            plate_groups=len({s.text for s in splits[name]}),preparation_status=dict(status),
            characters=len(data["y"]),class_counts=dict(sorted(Counter(data["labels"]).items())),
            unseen_classes=sorted(set(data["labels"])-set(train["labels"])),
            correct=correct,accuracy=correct/len(data["y"]),X_shape=list(data["X"].shape),
            X_dtype=str(data["X"].dtype),y_shape=list(data["y"].shape),y_dtype=str(data["y"].dtype))
        for path,label,prediction in zip(data["paths"],data["labels"],predicted):
            prediction_rows.append(dict(split=name,path=str(path.relative_to(args.characters)),
                                        label=label,predicted=ID_TO_CHAR[int(prediction)],
                                        correct=bool(ALPHABET.index(label)==prediction)))
        if name != "train":
            present=sorted(set(data["labels"])|{ID_TO_CHAR[int(p)] for p in predicted})
            matrix=np.zeros((len(present),len(present)),int)
            for label,p in zip(data["labels"],predicted): matrix[present.index(label),present.index(ID_TO_CHAR[int(p)])]+=1
            matrices[name]=dict(labels=present,matrix=matrix.tolist())
            ax=axes[0 if name=="validation" else 1]
            ax.imshow(matrix,cmap="Blues")
            for (r,c),value in np.ndenumerate(matrix):
                if value: ax.text(c,r,str(value),ha="center",va="center",fontsize=9,color="white" if value>matrix.max()/2 else "black")
            ax.set_xticks(range(len(present)),present); ax.set_yticks(range(len(present)),present)
            ax.set_xlabel("Dự đoán"); ax.set_ylabel("Nhãn thư mục")
            ax.set_title(f"{name}: {correct}/{len(predicted)} = {correct/len(predicted):.2%}")
    save(fig,output,"19_confusion_matrices.png")
    write_csv(output/"predictions.csv",prediction_rows)
    report["confusion_matrices"]=matrices
    wrong=[r for r in prediction_rows if r["split"]!="train" and not r["correct"]]
    fig,axes=plt.subplots(3,5,figsize=(13,9),constrained_layout=True)
    for ax in axes.flat: ax.axis("off")
    for ax,row in zip(axes.flat,wrong):
        crop=cv2.imread(str(args.characters/row["path"]),cv2.IMREAD_GRAYSCALE)
        show(ax,crop,f"{row['split']}: {row['label']} → {row['predicted']}\n{Path(row['path']).name}")
        ax.title.set_color("#c1121f")
    fig.suptitle("Các crop dự đoán khác nhãn thư mục; cần xem cả chất lượng crop và nhãn",fontsize=13)
    save(fig,output,"20_misclassified_crops.png")
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    vals=[report["splits"][name]["accuracy"]*100 for name in COLORS]
    bars=ax.bar(list(COLORS),vals,color=list(COLORS.values()))
    ax.bar_label(bars,labels=[f"{v:.2f}%" for v in vals]); ax.set_ylim(0,110)
    ax.set_ylabel("Accuracy ký tự (%)"); ax.set_title("Model XML hiện tại; chỉ tính các crop được giữ lại")
    save(fig,output,"21_saved_model_accuracy.png")

    # 22: Round trip vào file minh họa riêng, tuyệt đối không thay model gốc.
    demo_path=output/"roundtrip_demo.xml"
    save_svm(model,demo_path,metadata)
    reloaded,reloaded_metadata=load_ocr_model(demo_path)
    checks={name:bool(np.array_equal(data["predicted"],predict_svm(reloaded,data["X"]))) for name,data in sets.items()}
    assert all(checks.values()) and metadata==reloaded_metadata
    report["roundtrip"]=dict(predictions_equal=checks,metadata_equal=True,
                              model_original_unchanged=hashlib.sha256(args.model.read_bytes()).hexdigest()==model_hash)
    fig,ax=plt.subplots(figsize=(12,4),constrained_layout=True); ax.axis("off")
    text=("SVM đã huấn luyện\n540 biến đầu vào; 22 lớp; C=1\n\n"
          "save_svm() → roundtrip_demo.xml\n"
          "[opencv_ml_svm] + [ocr_metadata: JSON string]\n\n"
          "load_ocr_model() → HOG / alphabet / format khớp\n"
          "Dự đoán trước và sau lưu: giống nhau trên train, validation, test\n"
          "Model gốc trong models/ được giữ nguyên")
    ax.text(.5,.5,text,ha="center",va="center",fontsize=14,
            bbox=dict(boxstyle="round,pad=1",facecolor="#edf6f9",edgecolor="#277da1"))
    save(fig,output,"22_xml_roundtrip.png")

    report["checks"]=dict(source_unchanged=all(hashlib.sha256((REPO/n).read_bytes()).hexdigest()==v for n,v in initial_hashes.items()),
                           descriptors_finite=all(bool(np.isfinite(d["X"]).all()) for d in sets.values()),
                           group_overlap={f"{a}/{b}":sorted({s.text for s in splits[a]} & {s.text for s in splits[b]})
                                          for a,b in [("train","validation"),("train","test"),("validation","test")]})
    assert report["checks"]["source_unchanged"] and report["roundtrip"]["model_original_unchanged"]
    (output/"measurements.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(figures=len(list(output.glob("[0-9][0-9]_*.png"))),
                          hog_trace_max_abs_error=trace["max_abs_error"],
                          metrics={n:d["accuracy"] for n,d in report["splits"].items()},
                          roundtrip=checks,source_unchanged=True),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
