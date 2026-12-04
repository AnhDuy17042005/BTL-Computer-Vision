"""So sánh có kiểm soát để minh họa HOG + SVM, không đổi model đang dùng.

    pixi run python -B experiments/compare_hog_svm.py

Các phép chọn tham số chỉ dùng train/validation; không quét tham số trên test.
PCA chỉ phục vụ hình vẽ, không được đưa vào pipeline OCR hiện tại.
"""

import argparse
import hashlib
import json
from pathlib import Path

from explain_hog_svm_flow import (
    REPO, COLORS, SOURCES, load_sets, save, show, write_csv,
    cv2, np, plt, HOG, ID_TO_CHAR, extract_hog, load_ocr_model,
    train_svm, predict_svm,
)


def scores(model, feature_sets):
    return {name: float((predict_svm(model, X)==y).mean())
            for name,(X,y) in feature_sets.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--characters",type=Path,default=REPO/"data/characters")
    parser.add_argument("--model",type=Path,default=REPO/"models/SVM-OCR-2026-12-04_16-06-39.xml")
    parser.add_argument("--output",type=Path,default=REPO/"outputs/hog_svm_flow")
    args=parser.parse_args()
    output=args.output; output.mkdir(parents=True,exist_ok=True)
    hashes={name:hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in SOURCES}
    model_hash=hashlib.sha256(args.model.read_bytes()).hexdigest()
    sets=load_sets(args.characters)
    model,_=load_ocr_model(args.model)
    train=sets["train"]
    feature_sets={n:(sets[n]["X"],sets[n]["y"]) for n in ["train","validation"]}
    result={"note":"Exploratory comparisons on train/validation, not a model-selection guarantee.",
            "source_sha256":hashes,"C_sweep":[],"representations":[],"HOG_configs":[]}

    for c in [.001,.01,.1,1,10,100]:
        fitted=train_svm(train["X"],train["y"],c=c)
        result["C_sweep"].append(dict(c=c,**scores(fitted,feature_sets)))
    write_csv(output/"comparison_C.csv",result["C_sweep"])
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    for n in feature_sets:
        ax.semilogx([r["c"] for r in result["C_sweep"]],
                    [100*r[n] for r in result["C_sweep"]],"o-",label=n,color=COLORS[n])
    ax.set_xlabel("C (thang log)"); ax.set_ylabel("Accuracy ký tự (%)"); ax.set_ylim(0,105)
    ax.set_title("Chỉ thay C, giữ nguyên HOG và split; không dùng test để chọn C")
    ax.grid(alpha=.2); ax.legend()
    save(fig,output,"23_compare_C.png")

    raw_sets={n:(np.stack([i.ravel()/255. for i in sets[n]["images"]]).astype(np.float32),sets[n]["y"])
              for n in feature_sets}
    for name,features in [("Pixel / 255",raw_sets),("HOG",feature_sets)]:
        fitted=train_svm(*features["train"],c=1)
        result["representations"].append(dict(representation=name,dimensions=features["train"][0].shape[1],
                                              **scores(fitted,features)))
    write_csv(output/"comparison_representations.csv",result["representations"])
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    x=np.arange(2)
    for k,n in enumerate(feature_sets):
        vals=[100*r[n] for r in result["representations"]]
        bars=ax.bar(x+(k-.5)*.3,vals,width=.3,color=COLORS[n],label=n)
        ax.bar_label(bars,fmt="%.1f%%")
    ax.set_xticks(x,["Pixel / 255\n1536 chiều","HOG\n540 chiều"])
    ax.set_ylim(0,112); ax.set_ylabel("Accuracy (%)"); ax.legend()
    ax.set_title("C=1 cho cả hai: minh họa, chưa tối ưu riêng từng biểu diễn")
    save(fig,output,"24_compare_pixels_hog.png")

    configs=[("Thô",(32,32),(16,16),(16,16)),
             ("Hiện tại",(16,16),(8,8),(8,8)),
             ("Cell nhỏ",(16,16),(8,8),(4,4))]
    for name,block,stride,cell in configs:
        descriptor=cv2.HOGDescriptor(_winSize=(32,48),_blockSize=block,_blockStride=stride,
                                    _cellSize=cell,_nbins=9,_gammaCorrection=False,_signedGradient=False)
        features={n:(np.stack([descriptor.compute(i).ravel() for i in sets[n]["images"]]).astype(np.float32),sets[n]["y"])
                  for n in feature_sets}
        fitted=train_svm(*features["train"],c=1)
        result["HOG_configs"].append(dict(name=name,block=list(block),stride=list(stride),cell=list(cell),
                                         dimensions=descriptor.getDescriptorSize(),**scores(fitted,features)))
    write_csv(output/"comparison_HOG_configs.csv",result["HOG_configs"])
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    x=np.arange(3)
    for k,n in enumerate(feature_sets):
        vals=[100*r[n] for r in result["HOG_configs"]]
        bars=ax.bar(x+(k-.5)*.3,vals,width=.3,color=COLORS[n],label=n); ax.bar_label(bars,fmt="%.1f%%")
    ax.set_xticks(x,[f"{r['name']}\n{r['dimensions']} chiều" for r in result["HOG_configs"]])
    ax.set_ylim(0,112); ax.set_ylabel("Accuracy (%)"); ax.legend()
    ax.set_title("Đổi hình học HOG; C giữ ở 1; chưa kết luận cấu hình tối ưu")
    save(fig,output,"25_compare_HOG_configs.png")

    original=cv2.imread(str(output/"example_char_00.png"),cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise RuntimeError("Chạy explain_hog_svm_flow.py trước để tạo example_char_00.png")
    shift_x=cv2.warpAffine(original,np.float32([[1,0,2],[0,1,0]]),(32,48),flags=cv2.INTER_NEAREST)
    shift_y=cv2.warpAffine(original,np.float32([[1,0,0],[0,1,2]]),(32,48),flags=cv2.INTER_NEAREST)
    variants=[("Gốc",original),("Dịch phải 2 px",shift_x),("Dịch xuống 2 px",shift_y),
              ("Giảm sáng 50%",(original*.5).astype(np.uint8)),
              ("Dày nét 3×3",cv2.dilate(original,np.ones((3,3),np.uint8))),
              ("Đảo trắng/đen",255-original)]
    base=extract_hog(original)
    fig,axes=plt.subplots(2,6,figsize=(16,7),constrained_layout=True)
    result["perturbations"]=[]
    for k,(name,image) in enumerate(variants):
        vector=extract_hog(image)
        similarity=float(vector@base/(np.linalg.norm(vector)*np.linalg.norm(base)))
        prediction=ID_TO_CHAR[int(predict_svm(model,vector)[0])]
        show(axes[0,k],image,f"{name}\nDự đoán: {prediction}\nCosine với gốc: {similarity:.4f}")
        axes[1,k].plot(vector,lw=.5); axes[1,k].set_ylim(0,.65); axes[1,k].set_title("HOG 540 chiều")
        axes[1,k].tick_params(labelsize=7)
        result["perturbations"].append(dict(name=name,predicted=prediction,cosine=similarity))
    fig.suptitle("Thử nghiệm trên một crop; không phải augmentation hoặc bảo đảm bất biến",fontsize=13)
    save(fig,output,"26_hog_perturbations.png")

    # 27: Số crop khớp không đủ bảo đảm nhãn đúng: tình huống dựng có chủ đích.
    example=[cv2.imread(str(output/f"example_char_{i:02d}.png"),cv2.IMREAD_GRAYSCALE) for i in range(9)]
    faulty=example[:2]+[example[1]]+example[3:]  # Mất V, lặp crop 9; vẫn 9 ảnh.
    labels="59V107473"
    fig,axes=plt.subplots(2,9,figsize=(15,6),constrained_layout=True)
    for r,images in enumerate([example,faulty]):
        for k,(ax,image,label) in enumerate(zip(axes[r],images,labels)):
            show(ax,image,f"Crop {k}\nNhãn ghép: {label}")
            if r==1 and k==2: ax.title.set_color("red")
    fig.suptitle("Hàng trên: crop gốc. Hàng dưới: tình huống giả lập mất V, lặp 9\n"
                 "Cả hai đều có 9 crop; kiểm tra số lượng vẫn cho qua hàng dưới",fontsize=13)
    save(fig,output,"27_count_match_label_trap.png")

    # 28: PCA fitted trên train chỉ để quan sát, tuyệt đối không train lại OCR ở 2D.
    center=train["X"].mean(axis=0)
    _,singular,basis=np.linalg.svd(train["X"]-center,full_matrices=False)
    projected=(train["X"]-center)@basis[:2].T
    explained=singular[:2]**2/np.sum(singular**2)
    fig,ax=plt.subplots(figsize=(11,8),constrained_layout=True)
    cmap=plt.get_cmap("tab20")
    for k,label in enumerate(sorted(set(train["labels"]))):
        mask=np.array(train["labels"])==label
        ax.scatter(projected[mask,0],projected[mask,1],s=35,label=label,c=[cmap(k%20)],alpha=.75)
        centroid=projected[mask].mean(axis=0)
        ax.text(*centroid,label,fontsize=10,weight="bold")
    ax.set_xlabel(f"PC1: {explained[0]:.1%} phương sai"); ax.set_ylabel(f"PC2: {explained[1]:.1%} phương sai")
    ax.set_title("Chiếu HOG train 540D → 2D chỉ để nhìn; SVM thực tế vẫn học 540D")
    ax.legend(ncol=2,bbox_to_anchor=(1.02,1),loc="upper left",title="Nhãn thư mục")
    save(fig,output,"28_hog_pca_view_only.png")
    result["PCA_view_only"]=dict(explained_variance_ratio=explained.tolist(),fit_on="train",used_in_OCR=False)
    result["checks"]=dict(source_unchanged=all(hashlib.sha256((REPO/n).read_bytes()).hexdigest()==h for n,h in hashes.items()),
                           original_model_unchanged=hashlib.sha256(args.model.read_bytes()).hexdigest()==model_hash)
    assert all(result["checks"].values())
    (output/"comparisons.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
