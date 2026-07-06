
import yaml, torch, cv2, numpy as np, pandas as pd
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm

def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu")
    from torchvision import models
    import torch.nn as nn
    classes = ck["classes"]; img_size = ck["img_size"]
    base = models.resnet18(weights=None)
    in_features = base.fc.in_features
    base.fc = nn.Identity()
    head = nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, len(classes))
    )
    model = nn.Sequential(base, head)
    model.load_state_dict(ck["model"]); model.eval()
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return model, tf, classes

def main(in_dir, ckpt, out_csv):
    model, tf, classes = load_model(ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    rows = []
    for p in tqdm(sorted(Path(in_dir).rglob("*.png")), desc="Infer"):
        img = cv2.imread(str(p))[:,:,::-1]
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            prob = torch.softmax(logits,1).cpu().numpy()[0]
        rows.append({"path": str(p), "pred": classes[int(prob.argmax())],
                     **{f"p_{c}": float(prob[i]) for i,c in enumerate(classes)}})

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("Saved", out_csv)

if __name__=="__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--out_csv", default="predictions.csv")
    args = ap.parse_args()
    main(args.in_dir, args.ckpt, args.out_csv)
