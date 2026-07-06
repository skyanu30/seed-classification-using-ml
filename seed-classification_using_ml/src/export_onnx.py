
import torch
import yaml
from pathlib import Path
from torchvision import models
import torch.nn as nn

def build_model(num_classes, emb_dim=128):
    base = models.resnet18(weights=None)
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
    ckpt_path = Path("models/best.pt")
    ck = torch.load(ckpt_path, map_location="cpu")

    classes = ck["classes"]
    img_size = ck["img_size"]

    model = build_model(len(classes), 128)
    model.load_state_dict(ck["model"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    out_path = "models/best.onnx"
    torch.onnx.export(
        model, dummy, out_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        do_constant_folding=True
    )
    print(f"Exported ONNX -> {out_path}")

if __name__ == "__main__":
    main()
