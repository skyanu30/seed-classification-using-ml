
import yaml, torch, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models
from torch import nn, optim
from tqdm import tqdm
from dataset import SeedDataset

def build_model(num_classes, emb_dim=128):
    base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = base.fc.in_features
    base.fc = nn.Identity()
    head = nn.Sequential(
        nn.Linear(in_features, emb_dim),
        nn.ReLU(inplace=True),
        nn.Linear(emb_dim, num_classes)
    )
    return nn.Sequential(base, head)

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    classes = cfg["classes"]

    crops_idx = Path(cfg["data"]["crops_dir"]) / "crops_index.csv"
    labels_csv = Path(cfg["data"]["labels_csv"])
    df_crops = pd.read_csv(crops_idx)
    df_labels = pd.read_csv(labels_csv)  # columns: image,seed_id,label
    df = df_crops.merge(df_labels, on=["image","seed_id"])

    train_df, val_df = train_test_split(
        df, 
        test_size=cfg["data"]["split"]["val_ratio"],
        stratify=df["label"] if cfg["data"]["split"]["stratify"] else None,
        random_state=cfg["seed"]
    )

    train_ds = SeedDataset(train_df, classes, cfg["data"]["img_size"], aug=True, cfg=cfg)
    val_ds   = SeedDataset(val_df, classes, cfg["data"]["img_size"], aug=False, cfg=cfg)

    train_dl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2)
    val_dl   = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=2)

    model = build_model(num_classes=len(classes), emb_dim=cfg["odv"]["embedding_dim"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    opt = optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    out_dir = Path(cfg["export"]["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{cfg['train']['epochs']}")
        for xb, yb in pbar:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward(); opt.step()
            pbar.set_postfix(loss=float(loss))

        # validation
        model.eval(); correct=total=0
        with torch.no_grad():
            for xb,yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total += yb.numel()
        acc = correct/total
        print(f"Val acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model": model.state_dict(),
                "classes": classes,
                "img_size": cfg["data"]["img_size"]
            }, out_dir/"best.pt")
            print("Saved best.pt")

if __name__ == "__main__":
    main()
