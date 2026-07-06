
import streamlit as st
import cv2, numpy as np, pandas as pd, yaml, os
import onnxruntime as ort
from pathlib import Path
from torchvision import transforms
from src.preprocess import crop_tray
# from src.odv import ODVDetector  # Optional: enable when embeddings available

st.set_page_config(page_title="Seed Classification AI", layout="wide")
st.title("🌾 Seed Classification – Pure / ODV / Weed / Inert")

cfg = yaml.safe_load(open("config.yaml"))
classes = cfg["classes"]; img_size = cfg["data"]["img_size"]

# ONNX session
providers = ["CPUExecutionProvider"]
sess = ort.InferenceSession("models/best.onnx", providers=providers)
tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def run_onnx(img_bgr):
    img_rgb = img_bgr[:,:,::-1]
    x = tf(img_rgb).unsqueeze(0).numpy()
    out = sess.run(None, {"input": x})[0][0]
    return out

up = st.file_uploader("Upload a tray photo", type=["jpg","jpeg","png"])
if up:
    raw_bytes = up.read()
    npimg = np.frombuffer(raw_bytes, np.uint8)
    bgr = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Tray", use_container_width=True)

    st.info("Extracting seeds (Lab b* + morphology)...")
    tmp = f"/tmp/{up.name}"
    with open(tmp,"wb") as f: f.write(raw_bytes)
    rows = crop_tray(tmp, "/tmp/crops", cfg["data"]["min_area"], cfg["data"]["pad_px"])

    preds = []
    grid_imgs = []
    for r in rows:
        seed = cv2.imread(r["crop_path"])
        probs = run_onnx(seed)
        pred = classes[int(np.argmax(probs))]
        preds.append({"seed_id": r["seed_id"], "pred": pred,
                      **{f"p_{c}": float(probs[i]) for i,c in enumerate(classes)}})
        grid_imgs.append(cv2.cvtColor(seed, cv2.COLOR_BGR2RGB))

    df = pd.DataFrame(preds)
    st.subheader("Predictions")
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode()
    st.download_button("Download CSV", csv, file_name="seed_predictions.csv")

    st.caption(f"Total seeds: {len(df)}")
