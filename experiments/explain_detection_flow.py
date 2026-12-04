"""Tạo ảnh minh họa và số liệu cho detect.py / geometry.py hiện tại.

Chạy: pixi run python -B experiments/explain_detection_flow.py
Không sửa module thuật toán hoặc dữ liệu nguồn. Các ảnh minh họa theo
kết quả chạy thực tế; không dùng nhãn biển để chọn ứng viên.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/plate-flow-matplotlib")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, ConnectionPatch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.detect import (
    choose_candidate, crop_plate, detect_plate, draw_candidates, find_candidates,
)
from src.geometry import order_corners, rectify_plate
from src.preprocessing import make_bright_mask, preprocess

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
COLORS = ["#e63946", "#0077b6", "#2a9d8f", "#9b5de5"]


def show(ax, image, title, axes=False):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax.set_title(title, fontsize=11, pad=9)
    if not axes:
        ax.axis("off")


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def component_rows(gray, candidate):
    x, y, w, h = candidate["bbox"]
    threshold, binary = cv2.threshold(
        gray[y:y+h, x:x+w], 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    _, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    rows = []
    for index, (cx, cy, cw, ch, area) in enumerate(stats[1:], 1):
        reasons = []
        if not .18*h <= ch <= .9*h: reasons.append("height")
        if not .015*w <= cw <= .3*w: reasons.append("width")
        if area < 8: reasons.append("area")
        if ch/cw < .9: reasons.append("height/width")
        rows.append({
            "id": index, "x": int(cx), "y": int(cy),
            "width": int(cw), "height": int(ch), "area_pixels": int(area),
            "accepted": not reasons, "rejection_reasons": reasons,
        })
    return float(threshold), binary, labels, centers, rows


def raw_contour_report(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    counts = {"all": len(contours), "after_size": 0, "after_area": 0,
              "after_aspect": 0, "after_extent": 0}
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if w < 10 or h < 10: continue
        counts["after_size"] += 1
        if not .002 <= w*h/mask.size <= .15: continue
        counts["after_area"] += 1
        if not .65 <= w/h <= 6: continue
        counts["after_aspect"] += 1
        if cv2.contourArea(contour)/(w*h) < .4: continue
        counts["after_extent"] += 1
    return contours, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("data/images/0003_07398_b.jpg"))
    parser.add_argument("--output", type=Path, default=Path("outputs/detection_flow"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(args.image))
    original = image.copy()
    result = detect_plate(image)
    _, pre = preprocess(image)
    gray = pre["gray"]
    mask, mask_debug = make_bright_mask(gray)
    global_threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, filter_counts = raw_contour_report(mask)
    candidates = find_candidates(mask)
    chosen = choose_candidate(candidates, gray)
    if chosen is None:
        raise RuntimeError("Ảnh minh họa cần có ứng viên được chọn")
    x, y, w, h = chosen["bbox"]
    chosen_index = next(i for i, c in enumerate(candidates, 1) if c["bbox"] == chosen["bbox"])
    raw = crop_plate(image, chosen)
    plate = result["plate"]

    # 01: cùng một ảnh qua bước xám, threshold, closing.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    show(axes[0,0], image, f"Ảnh đầu vào: {image.shape[1]} × {image.shape[0]} pixel, BGR")
    show(axes[0,1], gray, "Ảnh xám thực sự được detector sử dụng")
    show(axes[1,0], mask_debug["bright_binary"], f"THRESH_BINARY + Otsu: T = {global_threshold:.0f}")
    show(axes[1,1], mask, "Closing với kernel chữ nhật 5 × 5")
    save(fig, output / "01_input_and_mask.png")

    # 02: contour so với vùng đã lọc.
    contour_view = image.copy()
    rng = np.random.default_rng(42)
    for contour in contours:
        color = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.drawContours(contour_view, [contour], -1, color, 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    show(axes[0], contour_view, f"Tất cả {len(contours)} contour trên mặt nạ")
    show(axes[1], draw_candidates(image, candidates), f"Còn {len(candidates)} ứng viên sau lọc hình học")
    save(fig, output / "02_contours_and_candidates.png")

    # 03: ý nghĩa area, extent và từng bộ lọc.
    local_contour = chosen["contour"].astype(np.float32) - np.float32([[[x, y]]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    show(axes[0], cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), f"Ứng viên {chosen_index}: bbox {w} × {h}", axes=True)
    axes[0].add_patch(Polygon(local_contour[:,0,:], closed=True,
                             facecolor="#00b4d8", edgecolor="#0077b6", alpha=.38))
    axes[0].add_patch(Rectangle((-.5,-.5),w,h,fill=False,edgecolor="#e63946",linewidth=2))
    axes[0].set_xlabel("x cục bộ (cột)")
    axes[0].set_ylabel("y cục bộ (hàng)")
    labels_filter = ["Ban đầu", "Kích thước", "Tỷ lệ diện tích", "Tỷ lệ w/h", "Extent"]
    values = list(filter_counts.values())
    bars = axes[1].barh(labels_filter, values, color=["#adb5bd"]+["#457b9d"]*4)
    axes[1].invert_yaxis()
    axes[1].bar_label(bars, padding=4)
    axes[1].set_xlim(0, max(values)*1.18)
    axes[1].set_xlabel("Số contour còn lại sau mỗi bước")
    axes[1].set_title("Bộ lọc được áp dụng tuần tự")
    save(fig, output / "03_geometric_filters.png")

    # 04: toàn bộ ứng viên và threshold riêng trong mỗi crop.
    analyses, candidate_records = [], []
    fig, axes = plt.subplots(2, len(candidates), figsize=(3*len(candidates), 5), squeeze=False,
                             layout="constrained")
    for col, candidate in enumerate(candidates):
        cx, cy, cw, ch = candidate["bbox"]
        threshold, binary, labels, centers, rows = component_rows(gray, candidate)
        count = sum(r["accepted"] for r in rows)
        char_score = max(0., 1-abs(count-8)/8)
        score = 2*char_score + candidate["extent"] if count >= 4 else None
        analyses.append((threshold, binary, labels, centers, rows))
        candidate_records.append({
            "candidate_id": col+1, "bbox": list(candidate["bbox"]),
            "aspect_ratio": candidate["aspect_ratio"], "area_ratio": candidate["area_ratio"],
            "extent": candidate["extent"], "contour_area": cv2.contourArea(candidate["contour"]),
            "local_otsu_threshold": threshold, "foreground_components": len(rows),
            "accepted_components": count, "character_score": char_score,
            "score": score, "selected": col+1 == chosen_index,
        })
        show(axes[0,col], gray[cy:cy+ch,cx:cx+cw], f"Ứng viên {col+1}\n{cw} × {ch} pixel")
        show(axes[1,col], binary, f"Đảo nhị phân: T={threshold:.0f}\nGiữ {count}/{len(rows)} thành phần")
    save(fig, output / "04_candidate_contents.png")

    # 05: các thành phần của ứng viên được chọn.
    threshold, binary, labels, centers, rows = analyses[chosen_index-1]
    colored = np.zeros((*binary.shape,3), np.uint8)
    for component in rows:
        colored[labels == component["id"]] = (65, 190, 65) if component["accepted"] else (70,70,210)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    show(axes[0], gray[y:y+h,x:x+w], "Crop xám: vẫn có chữ, nền, viền")
    show(axes[1], binary, f"THRESH_BINARY_INV: T = {threshold:.0f}")
    show(axes[2], colored, "Xanh: giữ; đỏ: loại; số: ID thành phần")
    for component in rows:
        cx, cy = centers[component["id"]]
        axes[2].text(cx,cy,str(component["id"]), color="white",fontsize=9,weight="bold",
                     ha="center",va="center",bbox={"facecolor":"black","alpha":.55,"pad":1})
    save(fig, output / "05_connected_components.png")

    # 06: hệ tọa độ cắt ảnh.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    show(axes[0], image, f"Khung trên ảnh gốc: ({x}, {y}, {w}, {h})", axes=True)
    axes[0].add_patch(Rectangle((x-.5,y-.5),w,h,fill=False,edgecolor="#ffb703",linewidth=2))
    axes[0].annotate(f"({x}, {y})",(x,y),(x-115,y-30),color="#f77f00",
                     arrowprops={"arrowstyle":"->","color":"#f77f00"},weight="bold")
    axes[0].set_xlabel("x / cột")
    axes[0].set_ylabel("y / hàng")
    show(axes[1], raw, f"image[{y}:{y+h}, {x}:{x+w}]\nẢnh crop: shape = {raw.shape}", axes=True)
    axes[1].set_xlabel("x cục bộ: 0 … w−1")
    axes[1].set_ylabel("y cục bộ: 0 … h−1")
    save(fig, output / "06_crop_coordinates.png")

    # 07: khung thẳng, contour và khung xoay.
    rect = cv2.minAreaRect(chosen["contour"])
    corners = cv2.boxPoints(rect)
    points = order_corners(corners)
    center = points.mean(axis=0)
    angles = np.arctan2(corners[:,1]-center[1],corners[:,0]-center[0])
    sorted_indices = np.argsort(angles)
    sorted_points = corners[sorted_indices]
    start = int(np.argmin(sorted_points.sum(axis=1)))
    tl,tr,br,bl = points
    width = float(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
    height = float(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr)))
    out_h,out_w = plate.shape[:2]
    target = np.float32([[0,0],[out_w-1,0],[out_w-1,out_h-1],[0,out_h-1]])
    matrix = cv2.getPerspectiveTransform(points,target)
    fig, ax = plt.subplots(figsize=(7,5),layout="constrained")
    show(ax,image,"Contour (xanh dương), bbox (cam), khung xoay (xanh lá)",axes=True)
    ax.add_patch(Polygon(chosen["contour"][:,0,:],closed=True,fill=False,edgecolor="#0077b6",linewidth=1.3))
    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor="#fb8500",linewidth=1.8,linestyle="--"))
    ax.add_patch(Polygon(points,closed=True,fill=False,edgecolor="#2a9d8f",linewidth=2))
    for i,(point,role) in enumerate(zip(points,["TL","TR","BR","BL"])):
        ax.scatter(*point,c=COLORS[i],s=45,zorder=5)
        offset = [(-18,-10),(6,-8),(6,12),(-22,12)][i]
        ax.annotate(role,point,xytext=offset,textcoords="offset points",color=COLORS[i],weight="bold")
    ax.set_xlim(x-25,x+w+25)
    ax.set_ylim(y+h+25,y-25)
    ax.set_xlabel("x trên ảnh gốc")
    ax.set_ylabel("y trên ảnh gốc")
    save(fig,output / "07_rotated_rectangle.png")

    # 08: nhãn góc nguồn và thứ tự chuẩn.
    fig, axes = plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for ax,title,pts in [(axes[0],"Thứ tự gốc từ boxPoints(): P0 → P1 → P2 → P3",corners),
                         (axes[1],"order_corners(): TL → TR → BR → BL",points)]:
        show(ax,image,title,axes=True)
        ax.set_xlim(x-22,x+w+22);ax.set_ylim(y+h+22,y-22)
        ax.scatter(*center,c="black",marker="+",s=90)
        ax.text(center[0],center[1]+5,"Tâm",ha="center",fontsize=9)
        for i,point in enumerate(pts):
            ax.scatter(*point,c=COLORS[i],s=45,zorder=5)
            ax.annotate(f"P{i}" if ax is axes[0] else ["TL","TR","BR","BL"][i],point,
                        xytext=(4,-13),textcoords="offset points",color=COLORS[i],weight="bold")
            nxt=pts[(i+1)%4]
            ax.annotate("",xy=point+.82*(nxt-point),xytext=point+.15*(nxt-point),
                        arrowprops={"arrowstyle":"->","color":COLORS[i],"lw":2})
        ax.set_xlabel("x");ax.set_ylabel("y (tăng xuống dưới)")
    save(fig,output / "08_corner_order.png")

    # 09: cặp tương ứng nguồn / đích.
    fig, axes = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    show(axes[0],image,"Bốn góc nguồn trên ảnh gốc",axes=True)
    axes[0].set_xlim(x-25,x+w+25);axes[0].set_ylim(y+h+25,y-25)
    show(axes[1],plate,f"Ảnh đích: {out_w} × {out_h}",axes=True)
    for i,(source,destination,role) in enumerate(zip(points,target,["TL","TR","BR","BL"])):
        axes[0].scatter(*source,c=COLORS[i],s=50,zorder=5)
        axes[1].scatter(*destination,c=COLORS[i],s=50,zorder=5)
        axes[0].annotate(role,source,xytext=(4,-10),textcoords="offset points",color=COLORS[i],weight="bold")
        axes[1].annotate(f"{role} ({int(destination[0])}, {int(destination[1])})",destination,
                         xytext=(5,12) if i in (0,3) else (-100,12),textcoords="offset points",
                         color=COLORS[i],fontsize=9,weight="bold")
    axes[1].set_xlim(-10,out_w+10);axes[1].set_ylim(out_h+15,-15)
    save(fig,output / "09_source_target_mapping.png")

    # 10: ảnh gần ngang và ảnh nghiêng tự nhiên, cùng kích thước hiển thị.
    fig, axes = plt.subplots(2,3,figsize=(11,6.8),layout="constrained")
    for row,name in enumerate([args.image.stem,"040"]):
        im = image if row == 0 else cv2.imread(str(args.image.parent / "040.jpg"))
        _,d=preprocess(im);m,_=make_bright_mask(d["gray"])
        candidate=choose_candidate(find_candidates(m),d["gray"])
        crop=crop_plate(im,candidate);corrected=rectify_plate(im,candidate)
        crop=cv2.resize(crop,(200,round(200*crop.shape[0]/crop.shape[1])),interpolation=cv2.INTER_CUBIC)
        pts=order_corners(cv2.boxPoints(cv2.minAreaRect(candidate["contour"])))
        hh,ww=corrected.shape[:2]
        dst=np.float32([[0,0],[ww-1,0],[ww-1,hh-1],[0,hh-1]])
        wrong_matrix=cv2.getPerspectiveTransform(cv2.boxPoints(cv2.minAreaRect(candidate["contour"])),dst)
        wrong=cv2.warpPerspective(im,wrong_matrix,(ww,hh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        show(axes[row,0],crop,f"{name}: chỉ crop + resize")
        show(axes[row,1],corrected,"Có sắp góc và nắn ảnh")
        show(axes[row,2],wrong,"Bỏ bước sắp góc: ghép sai hướng")
    save(fig,output / "10_rectification_comparison.png")

    # 11: minh họa liên thông 4 / 8 bằng ma trận nhỏ.
    grid=np.array([[1,0,0],[0,1,0],[0,0,1]],dtype=np.uint8)
    fig,axes=plt.subplots(1,2,figsize=(7,3.3),layout="constrained")
    for ax,connectivity in zip(axes,[4,8]):
        count,component_labels=cv2.connectedComponents(grid,connectivity=connectivity)
        ax.imshow(component_labels,cmap="tab10",vmin=0,vmax=9,interpolation="nearest")
        for yy in range(3):
            for xx in range(3):
                ax.text(xx,yy,str(grid[yy,xx]),ha="center",va="center",fontsize=18,color="white")
        ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which="minor",color="white",linewidth=2)
        ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f"Liên thông {connectivity}: {count-1} thành phần trắng")
    save(fig,output / "11_connectivity.png")

    # 12: ghép cùng ảnh vào ba hệ tọa độ, không đổi tỷ lệ cưỡng bức.
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),layout="constrained")
    show(axes[0],image,f"Ảnh gốc: {image.shape[1]} × {image.shape[0]}")
    show(axes[1],raw,f"Crop bbox: {w} × {h}")
    show(axes[2],plate,f"Ảnh nắn: {out_w} × {out_h}")
    save(fig,output / "12_output_images.png")

    # Lưu ảnh nguyên và số liệu độc lập với ảnh minh họa.
    for key,value in result["debug"].items():
        cv2.imwrite(str(output / f"debug_{key}.png"),value)
    scalar_chosen={key:value for key,value in chosen.items() if key not in ("contour","character_mask")}
    scalar_chosen["bbox"]=list(scalar_chosen["bbox"])
    report={
        "input":str(args.image),"input_shape_hwc":list(image.shape),"opencv_version":cv2.__version__,
        "source_sha256":{file:hashlib.sha256((REPO/file).read_bytes()).hexdigest()
                         for file in ["src/detect.py","src/geometry.py","src/preprocessing.py"]},
        "global_otsu_threshold":global_threshold,"filter_counts":filter_counts,
        "candidates":candidate_records,"selected_id":chosen_index,"selected":scalar_chosen,
        "selected_components":rows,"selected_local_otsu_threshold":threshold,
        "raw_corners":corners.tolist(),"center":center.tolist(),
        "raw_corner_angles_radians":angles.tolist(),"angle_sort_indices":sorted_indices.tolist(),
        "roll_start_index":start,"ordered_corners":points.tolist(),
        "width_estimate":width,"height_estimate":height,"target_corners":target.tolist(),
        "homography":matrix.tolist(),"output_shape_hwc":list(plate.shape),
        "input_unchanged":bool(np.array_equal(image,original)),
    }
    (output/"measurements.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (output/"candidates.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(candidate_records[0]));writer.writeheader();writer.writerows(candidate_records)
    with (output/"components.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    archive_path=output/"detection_flow_figures.zip"
    with zipfile.ZipFile(archive_path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.suffix in {".png",".csv",".json"}:
                archive.write(path,path.name)
        archive.write(Path(__file__),"explain_detection_flow.py")
    print(json.dumps({key:report[key] for key in ["input_shape_hwc","global_otsu_threshold","filter_counts","selected","width_estimate","height_estimate","output_shape_hwc","input_unchanged"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
