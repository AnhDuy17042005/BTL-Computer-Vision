"""Tạo hình, số liệu và kiểm tra flow segment.py hiện tại; không sửa source.

Chạy từ thư mục gốc:
    pixi run python -B experiments/explain_segmentation_flow.py

Hai ảnh minh họa không được dùng để suy ra độ chính xác toàn dataset.
Không đọc nhãn nguồn để quyết định vị trí hoặc số lượng crop.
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
from matplotlib.patches import Rectangle
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.detect import detect_plate
from src.segment import (
    CHAR_SIZE, clear_outer_border, extract_characters, normalize_character,
    segment_chars, split_lines, threshold_plate,
)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
STAGES = [
    "Foreground", "Chiều cao", "Rộng tối thiểu", "Rộng tối đa",
    "Diện tích và h/w", "Dải hẹp sát cạnh",
]


def show(ax, image, title, axes=False):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
    ax.set_title(title, fontsize=10, pad=9)
    if not axes:
        ax.axis("off")


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def normalization_record(raw):
    points = cv2.findNonZero(raw)
    x, y, width, height = cv2.boundingRect(points)
    target_width, target_height = CHAR_SIZE
    scale = min((target_width - 4) / width, (target_height - 4) / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    return {
        "foreground_bbox": [x, y, width, height], "scale": scale,
        "resized_wh": [new_width, new_height],
        "canvas_wh": [target_width, target_height],
        "left": left, "top": top,
        "right_padding": target_width - left - new_width,
        "bottom_padding": target_height - top - new_height,
    }


def trace_components(cleaned, start, end, line_index):
    """Đo lại các predicate để giải thích; đối chiếu với hàm source thực tế."""
    line = cleaned[start:end, :]
    height, width = line.shape
    count, labels, stats, centers = cv2.connectedComponentsWithStats(line, connectivity=8)
    rows = []
    funnel = [count - 1] + [0] * 5
    for component_id, component in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, component)
        near_side = x < .05 * width or x + w > .95 * width
        tests = [
            h >= .4 * height,
            w >= max(3, .025 * width),
            w <= .3 * width,
            area >= 12 and h / w >= .9,
            not (near_side and w < .04 * width),
        ]
        prefix = True
        for stage, passed in enumerate(tests, 1):
            prefix = prefix and passed
            funnel[stage] += int(prefix)
        failed = [STAGES[i + 1] for i, passed in enumerate(tests) if not passed]
        crop_region = line[y:y+h, x:x+w]
        isolated = np.where(labels[y:y+h, x:x+w] == component_id, 255, 0).astype(np.uint8)
        rows.append({
            "line": line_index, "component_id": component_id,
            "bbox_local": [x, y, w, h], "bbox_plate": [x, y + start, w, h],
            "area_pixels": area, "height_ratio": h / height,
            "width_ratio": w / width, "aspect_hw": h / w,
            "near_side": bool(near_side), "accepted": bool(all(tests)),
            "first_rejection": failed[0] if failed else None,
            "failed_conditions": failed,
            "foreign_pixels_inside_bbox": int(np.count_nonzero(crop_region) - np.count_nonzero(isolated)),
        })
    extracted = extract_characters(cleaned, start, end, line_index)
    accepted_rows = sorted([row for row in rows if row["accepted"]], key=lambda row: row["bbox_plate"][0])
    assert [row["bbox_plate"] for row in accepted_rows] == [list(c["bbox"]) for c in extracted]
    for record, character in zip(accepted_rows, extracted):
        x, y, w, h = record["bbox_local"]
        expected = np.where(labels[y:y+h, x:x+w] == record["component_id"], 255, 0).astype(np.uint8)
        assert np.array_equal(expected, character["image"])
    return {
        "line_index": line_index, "region": [start, end],
        "shape_hw": list(line.shape), "foreground_components": count - 1,
        "funnel": funnel, "components": rows,
    }, labels, centers


def read_case(path):
    image = cv2.imread(str(path))
    detected = detect_plate(image)
    if detected["plate"] is None:
        raise RuntimeError(f"Không có ảnh biển cho minh họa: {path}")
    plate = detected["plate"]
    original = plate.copy()
    result = segment_chars(plate, line_count=2)
    assert np.array_equal(plate, original)
    binary, debug = threshold_plate(plate)
    cleaned, _ = clear_outer_border(binary)
    regions = split_lines(cleaned, 2)
    height, width = cleaned.shape
    margin = max(2, round(min(height, width) * .025))
    removed = (binary > 0) & (cleaned == 0)
    assert np.array_equal(binary[margin:-margin, margin:-margin],
                          cleaned[margin:-margin, margin:-margin])
    assert np.array_equal(np.vstack(result["lines"]), cleaned)
    projection = (cleaned > 0).sum(axis=1).astype(float)
    smoothed = np.convolve(projection, np.ones(5)/5, mode="same")
    line_records, label_images, centers = [], [], []
    for line_index, (start, end) in enumerate(regions):
        trace, labels, centroid = trace_components(cleaned, start, end, line_index)
        line_records.append(trace)
        label_images.append(labels)
        centers.append(centroid)
    characters = result["characters"]
    assert [(c["line"], c["bbox"][0]) for c in characters] == sorted(
        (c["line"], c["bbox"][0]) for c in characters
    )
    character_records = []
    for index, character in enumerate(characters):
        normalized = character["image"]
        assert normalized.shape == (CHAR_SIZE[1], CHAR_SIZE[0])
        assert normalized.dtype == np.uint8
        assert set(np.unique(normalized).tolist()) <= {0, 255}
        assert not normalized[:2].any() and not normalized[-2:].any()
        assert not normalized[:, :2].any() and not normalized[:, -2:].any()
        x, y, w, h = character["bbox"]
        assert character["raw_image"].shape == (h, w)
        character_records.append({
            "reading_index": index, "line": character["line"], "index": character["index"],
            "bbox_plate": list(character["bbox"]), "raw_shape_hw": [h, w],
            "normalized_shape_hw": list(normalized.shape),
            **normalization_record(character["raw_image"]),
        })
    record = {
        "sample_id": path.stem, "plate_shape_hwc": list(plate.shape),
        "detector_bbox_original": list(detected["bbox"]),
        "margin": margin, "removed_foreground_pixels": int(removed.sum()),
        "line_regions": [list(region) for region in regions],
        "search_rows": [int(.35 * height), int(.65 * height)],
        "cut_row": regions[1][0],
        "projection_at_cut": float(projection[regions[1][0]]),
        "smoothed_at_cut": float(smoothed[regions[1][0]]),
        "projection": projection.tolist(), "smoothed_projection": smoothed.tolist(),
        "lines": line_records, "characters": character_records,
        "counts_by_line": [len([c for c in characters if c["line"] == i]) for i in range(2)],
        "character_count": len(characters), "debug_keys": list(result["debug"]),
        "normalized_strip_shape_hw": list(result["debug"]["normalized_characters"].shape),
        "input_unchanged": True,
    }
    return {
        "image": image, "plate": plate, "result": result, "binary": binary,
        "gray": debug["plate_gray"], "blurred": debug["plate_blurred"],
        "cleaned": cleaned, "record": record, "labels": label_images, "centers": centers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("data/images/0003_07398_b.jpg"))
    parser.add_argument("--second", type=Path, default=Path("data/images/040.jpg"))
    parser.add_argument("--output", type=Path, default=Path("outputs/segmentation_flow"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cases = [read_case(args.image), read_case(args.second)]
    main_case = cases[0]
    plate = main_case["plate"]
    binary = main_case["binary"]
    cleaned = main_case["cleaned"]
    result = main_case["result"]
    record = main_case["record"]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    for ax, image, title in zip(axes,
        [plate, main_case["gray"], main_case["blurred"], binary],
        ["Biển BGR đã nắn", "Ảnh xám", "Gaussian 3 × 3", "Adaptive Gaussian: 21, C=7"]):
        show(ax, image, title)
    save(fig, output/"01_threshold_flow.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for row, case in enumerate(cases):
        removed = (case["binary"] > 0) & (case["cleaned"] == 0)
        overlay = cv2.cvtColor(case["binary"], cv2.COLOR_GRAY2BGR)
        overlay[removed] = (50, 50, 230)
        for ax, im, title in zip(axes[row],
            [case["binary"], case["cleaned"], overlay],
            [case["record"]["sample_id"]+": trước xử lý",
             f'Dải mép {case["record"]["margin"]} pixel',
             "Đỏ: pixel foreground bị xóa"]):
            show(ax, im, title)
    save(fig, output/"02_outer_border.png")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for row, case in enumerate(cases):
        r = case["record"]; h = case["cleaned"].shape[0]
        show(axes[row,0], case["cleaned"], f'{r["sample_id"]}: chia tại y={r["cut_row"]}')
        axes[row,0].axhline(r["cut_row"]-.5, color="red", linewidth=1.5)
        axes[row,1].plot(r["projection"], np.arange(h), color="gray", alpha=.6, label="Gốc")
        axes[row,1].plot(r["smoothed_projection"], np.arange(h), color="#0077b6", label="Trung bình 5 hàng")
        axes[row,1].axhspan(r["search_rows"][0], r["search_rows"][1]-1,
                          color="#ffb703", alpha=.2, label="Vùng tìm")
        axes[row,1].axhline(r["cut_row"], color="red", linewidth=1.5)
        axes[row,1].set_ylim(h-1,0); axes[row,1].set_xlabel("Pixel trắng / hàng")
        axes[row,1].set_ylabel("Hàng y"); axes[row,1].legend(fontsize=7, loc="lower right")
        axes[row,1].set_title("Horizontal projection")
        for i, (start,end) in enumerate(r["line_regions"]):
            show(axes[row,i+2],case["cleaned"][start:end],
                 f"Dòng {i}: hàng [{start}, {end})")
    save(fig, output/"03_line_projection.png")

    grid = np.array([[1,0,0],[0,1,0],[0,0,1]], np.uint8)
    fig, axes = plt.subplots(1,2,figsize=(7,3.2),layout="constrained")
    for ax, connectivity in zip(axes,[4,8]):
        count, labels = cv2.connectedComponents(grid,connectivity=connectivity)
        ax.imshow(labels,cmap="tab10",vmin=0,vmax=9,interpolation="nearest")
        for y in range(3):
            for x in range(3):
                ax.text(x,y,str(grid[y,x]),color="white",fontsize=18,ha="center",va="center")
        ax.set_xticks(np.arange(-.5,3,1),minor=True); ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which="minor",color="white",linewidth=2)
        ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f"Liên thông {connectivity}: {count-1} thành phần")
    save(fig,output/"04_connectivity.png")

    fig, axes = plt.subplots(2,3,figsize=(12,5),layout="constrained")
    for i,line in enumerate(record["lines"]):
        start,end=line["region"]; labels=main_case["labels"][i]
        colored=np.zeros((*labels.shape,3),np.uint8)
        for component in line["components"]:
            colored[labels==component["component_id"]] = (60,185,60) if component["accepted"] else (60,60,200)
        show(axes[i,0],cleaned[start:end],f'Dòng {i}: {line["foreground_components"]} foreground')
        show(axes[i,1],colored,"Xanh: giữ; đỏ: loại; nền: đen")
        overlay=cv2.cvtColor(cleaned[start:end],cv2.COLOR_GRAY2BGR)
        for c in line["components"]:
            if c["accepted"]:
                x,y,w,h=c["bbox_local"];cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(0,255,0),1)
                axes[i,1].text(*main_case["centers"][i][c["component_id"]],
                              str(c["component_id"]),color="white",fontsize=8,ha="center",
                              bbox={"facecolor":"black","alpha":.5,"pad":1})
        show(axes[i,2],overlay,f'Các khung được giữ: {line["funnel"][-1]}')
    save(fig,output/"05_component_labels.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for ax,line in zip(axes,record["lines"]):
        bars=ax.barh(STAGES,line["funnel"],color="#457b9d")
        ax.invert_yaxis();ax.bar_label(bars,padding=3)
        ax.set_xlim(0,max(line["funnel"])*1.2)
        ax.set_title(f'Dòng {line["line_index"]}: lọc tuần tự')
        ax.set_xlabel("Số thành phần còn lại")
    save(fig,output/"06_component_filters.png")

    accepted=[(line,c) for line in record["lines"] for c in line["components"] if c["accepted"]]
    line,component=max(accepted,key=lambda pair:pair[1]["foreign_pixels_inside_bbox"])
    li=line["line_index"];start,end=line["region"];x,y,w,h=component["bbox_local"]
    source=cleaned[start:end][y:y+h,x:x+w]
    mask=main_case["labels"][li][y:y+h,x:x+w]==component["component_id"]
    isolated=np.where(mask,255,0).astype(np.uint8)
    removed_view=cv2.cvtColor(source,cv2.COLOR_GRAY2BGR)
    removed_view[(source>0)&~mask]=(50,50,230)
    fig,axes=plt.subplots(1,3,figsize=(8,3.6),layout="constrained")
    for ax,im,title in zip(axes,[source,removed_view,isolated],
        ["Cắt toàn bộ bbox","Đỏ: pixel của thành phần khác","Chỉ giữ labels == component_id"]):
        show(ax,im,title)
    save(fig,output/"07_component_isolation.png")
    isolation_example={"line":li,"component_id":component["component_id"],
                       "bbox_plate":component["bbox_plate"],
                       "foreign_pixels_removed":component["foreign_pixels_inside_bbox"]}

    lower=next(c for c in result["characters"] if c["line"]==1)
    x,gy,w,h=lower["bbox"];start,end=record["line_regions"][1];ly=gy-start
    fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    show(axes[0],plate,f"Ảnh biển: bbox ({x}, {gy}, {w}, {h})",axes=True)
    axes[0].axhline(start-.5,color="red",linewidth=1)
    axes[0].add_patch(Rectangle((x-.5,gy-.5),w,h,fill=False,edgecolor="#ffb703",linewidth=1.5))
    show(axes[1],cleaned[start:end],f"Dòng 1: bbox cục bộ ({x}, {ly}, {w}, {h})",axes=True)
    axes[1].add_patch(Rectangle((x-.5,ly-.5),w,h,fill=False,edgecolor="#ffb703",linewidth=1.5))
    show(axes[2],lower["raw_image"],f"Crop: gốc mới (0,0), shape ({h},{w})",axes=True)
    for ax in axes: ax.set_xlabel("x / cột");ax.set_ylabel("y / hàng")
    save(fig,output/"08_coordinate_frames.png")

    fig,axes=plt.subplots(3,3,figsize=(8,7),layout="constrained")
    normalization_examples=[]
    for row,index in enumerate([0,3,4]):
        c=result["characters"][index];raw=c["raw_image"];norm=c["image"]
        info=normalization_record(raw);rh,rw=raw.shape
        direct=cv2.resize(raw,CHAR_SIZE,interpolation=cv2.INTER_NEAREST)
        for ax,im,title in zip(axes[row],[raw,direct,norm],
            [f"Crop {index}: {rw} × {rh}","Resize trực tiếp 32 × 48",
             f'Giữ tỷ lệ: {info["resized_wh"][0]} × {info["resized_wh"][1]} + đệm']):
            show(ax,im,title)
        normalization_examples.append({"reading_index":index,**info})
    save(fig,output/"09_normalization_compare.png")

    c=result["characters"][0];raw=c["raw_image"];info=normalization_record(raw)
    x,y,w,h=info["foreground_bbox"];nw,nh=info["resized_wh"];left,top=info["left"],info["top"]
    resized=cv2.resize(raw[y:y+h,x:x+w],(nw,nh),interpolation=cv2.INTER_NEAREST)
    fig,axes=plt.subplots(1,3,figsize=(9,4.7),layout="constrained")
    show(axes[0],raw,f"Crop: {w} × {h}",axes=True)
    show(axes[1],resized,f"Fit trong 28 × 44: {nw} × {nh}",axes=True)
    show(axes[2],c["image"],f"Canvas 32 × 48: left={left}, top={top}",axes=True)
    axes[2].add_patch(Rectangle((1.5,1.5),28,44,fill=False,edgecolor="#ffb703",linewidth=1,linestyle="--"))
    axes[2].add_patch(Rectangle((left-.5,top-.5),nw,nh,fill=False,edgecolor="#2a9d8f",linewidth=1))
    for ax in axes:ax.set_xlabel("x");ax.set_ylabel("y")
    save(fig,output/"10_normalization_geometry.png")

    fig,axes=plt.subplots(2,2,figsize=(11,5),width_ratios=[1,2],layout="constrained")
    for row,case in enumerate(cases):
        show(axes[row,0],case["result"]["debug"]["segmented_plate"],
             f'{case["record"]["sample_id"]}: {case["record"]["counts_by_line"]} vùng')
        show(axes[row,1],case["result"]["debug"]["normalized_characters"],
             "Crop chuẩn hóa theo thứ tự đọc — mỗi ảnh 32 × 48")
    save(fig,output/"11_pipeline_result.png")

    blank_plate=np.zeros((153,200,3),np.uint8)
    blank_result=segment_chars(blank_plate)
    blank_character=normalize_character(np.zeros((12,8),np.uint8))
    assert not blank_result["characters"]
    assert "normalized_characters" not in blank_result["debug"]
    assert blank_character.shape==(48,32) and not blank_character.any()
    fig,axes=plt.subplots(1,3,figsize=(9,3.2),layout="constrained")
    show(axes[0],blank_plate,"Ảnh biển đen: kiểm tra kỹ thuật")
    show(axes[1],blank_result["debug"]["plate_binary"],"Threshold: không có foreground")
    show(axes[2],blank_character,"Ảnh ký tự toàn đen → canvas 32 × 48")
    save(fig,output/"12_empty_cases.png")

    # Crop kiểm soát để minh họa tham số line_count, không coi là benchmark một dòng.
    single_line=segment_chars(plate[:record["cut_row"]],line_count=1)
    technical_cases={
        "blank_plate":{"characters":len(blank_result["characters"]),
                       "line_regions":[list(r) for r in blank_result["line_regions"]],
                       "normalized_strip_present":"normalized_characters" in blank_result["debug"]},
        "blank_character":{"shape_hw":list(blank_character.shape),"white_pixels":int(np.count_nonzero(blank_character))},
        "controlled_one_line_crop":{"description":"Dòng trên cắt từ ảnh mẫu; không phải ảnh biển một dòng độc lập",
                                    "line_regions":[list(r) for r in single_line["line_regions"]],
                                    "extracted_regions":len(single_line["characters"])},
    }
    for key,value in result["debug"].items():
        cv2.imwrite(str(output/f"debug_{key}.png"),value)
    for c in result["characters"]:
        stem=f'line_{c["line"]}_char_{c["index"]}'
        cv2.imwrite(str(output/f"{stem}_raw.png"),c["raw_image"])
        cv2.imwrite(str(output/f"{stem}_normalized.png"),c["image"])
    report={
        "scope":"Hai ảnh minh họa và các kiểm tra kỹ thuật; không phải benchmark segmentation/OCR",
        "opencv_version":cv2.__version__,"numpy_version":np.__version__,
        "char_size_wh":list(CHAR_SIZE),
        "source_sha256":{name:hashlib.sha256((REPO/name).read_bytes()).hexdigest()
                         for name in ["src/segment.py","src/detect.py","src/geometry.py","src/preprocessing.py"]},
        "gaussian_kernel_3x1":cv2.getGaussianKernel(3,0).reshape(-1).tolist(),
        "cases":[case["record"] for case in cases],
        "isolation_example":isolation_example,"normalization_examples":normalization_examples,
        "technical_cases":technical_cases,
    }
    (output/"measurements.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    component_rows=[{"sample_id":case["record"]["sample_id"],**component}
                    for case in cases for line in case["record"]["lines"] for component in line["components"]]
    character_rows=[{"sample_id":case["record"]["sample_id"],**character}
                    for case in cases for character in case["record"]["characters"]]
    for name,rows in [("components.csv",component_rows),("characters.csv",character_rows)]:
        with (output/name).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with zipfile.ZipFile(output/"segmentation_flow_figures.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.suffix in {".png",".json",".csv"}:archive.write(path,path.name)
        archive.write(Path(__file__),Path(__file__).name)
    print(json.dumps({
        "cases":[{key:case["record"][key] for key in
                  ["sample_id","plate_shape_hwc","margin","removed_foreground_pixels","line_regions",
                   "cut_row","counts_by_line","character_count","normalized_strip_shape_hw"]}
                 for case in cases],
        "isolation_example":isolation_example,"technical_cases":technical_cases,
        "figure_count":len(list(output.glob("[0-9][0-9]_*.png"))),
    },ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
