
from fastapi import FastAPI, UploadFile, File
import uvicorn, torch, cv2, numpy as np
from torchvision import transforms

app = FastAPI()
model, tf, classes = None, None, None

def load():
    global model, tf, classes
    from infer_batch import load_model
    model, tf, classes = load_model("models/best.pt")
    model.to("cpu")

@app.on_event("startup")
def _load():
    load()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)[:,:,::-1]
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(x),1).numpy()[0]
    pred = classes[int(prob.argmax())]
    return {"pred": pred, "probs": {c: float(prob[i]) for i,c in enumerate(classes)}}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
