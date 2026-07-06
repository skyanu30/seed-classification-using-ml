
import cv2, os, argparse, pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import yaml

def crop_tray(img_path, out_dir, min_area=120, pad=8):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    H, W = img.shape[:2]

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    _, _, b = cv2.split(lab)
    b_blur = cv2.GaussianBlur(b, (5,5), 0)
    _, mask = cv2.threshold(b_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker, 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker, 2)

    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    cnts = sorted(cnts, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    tray_name = Path(img_path).name
    out_tray = Path(out_dir) / Path(tray_name).stem
    out_tray.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, c in enumerate(cnts, 1):
        x, y, w, h = cv2.boundingRect(c)
        x0 = max(x - pad, 0); y0 = max(y - pad, 0)
        x1 = min(x + w + pad, W); y1 = min(y + h + pad, H)
        crop = img[y0:y1, x0:x1]
        fn = out_tray / f"{i:03d}.png"
        cv2.imwrite(str(fn), crop)
        rows.append({"image": tray_name, "seed_id": f"{i:03d}", "crop_path": str(fn)})
    return rows

def main(cfg):
    raw = Path(cfg["data"]["raw_dir"])
    out = Path(cfg["data"]["crops_dir"])
    out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    images = list(raw.rglob("*.jpg")) + list(raw.rglob("*.png")) + list(raw.rglob("*.jpeg"))
    for p in tqdm(images, desc="Cropping trays"):
        all_rows += crop_tray(p, out, cfg["data"]["min_area"], cfg["data"]["pad_px"])

    pd.DataFrame(all_rows).to_csv(Path(out) / "crops_index.csv", index=False)
    print("Crops saved:", len(all_rows))

if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    main(cfg)
