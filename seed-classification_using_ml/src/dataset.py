
import torch, cv2
from torch.utils.data import Dataset
from torchvision import transforms

class SeedDataset(Dataset):
    def __init__(self, df, classes, img_size, aug=False, cfg=None):
        self.df = df.reset_index(drop=True)
        self.classes = classes
        self.class_to_idx = {c:i for i,c in enumerate(classes)}

        t = []
        if aug:
            if cfg and cfg["train"]["augment"]["hflip"]:
                t.append(transforms.RandomHorizontalFlip())
            if cfg:
                t.append(transforms.RandomRotation(cfg["train"]["augment"]["rotate_deg"]))
                cj = cfg["train"]["augment"]["color_jitter"]
                t.append(transforms.ColorJitter(*cj))
        t += [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ]
        self.tf = transforms.Compose(t)

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = cv2.imread(row.crop_path)[:,:,::-1]
        img = self.tf(img)
        y = self.class_to_idx[row.label]
        return img, y
