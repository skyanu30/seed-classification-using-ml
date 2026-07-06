
# Seed ML Complete (ONNX + Streamlit)

This package includes:
- Auto-cropping with Lab b* (OpenCV)
- PyTorch classifier training (ResNet18)
- ODV outlier detection (Isolation Forest)
- ONNX export + ONNX Runtime inference
- Streamlit UI
- FastAPI server

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Put tray images in data/raw/
python -m src.preprocess

# 2) Prepare labels at data/labels.csv (image,seed_id,label)
python -m src.train

# 3) Export ONNX
python -m src.export_onnx

# 4) Streamlit UI
streamlit run app/streamlit_app.py
```
