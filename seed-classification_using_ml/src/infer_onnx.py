
import onnxruntime as ort
import numpy as np
import cv2
import yaml
from torchvision import transforms

def load_onnx(onnx_path, img_size, classes, use_gpu=False):
    providers = ["CUDAExecutionProvider","CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return sess, tf, classes

def predict_onnx(sess, tf, classes, img_bgr):
    img_rgb = img_bgr[:,:,::-1]
    x = tf(img_rgb).unsqueeze(0).numpy()
    out = sess.run(None, {"input": x})[0][0]
    idx = int(np.argmax(out))
    return classes[idx], out

if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    classes = cfg["classes"]; img_size = cfg["data"]["img_size"]
    sess, tf, _ = load_onnx("models/best.onnx", img_size, classes)
    img = cv2.imread("data/crops/sample.png")
    pred, probs = predict_onnx(sess, tf, classes, img)
    print(pred, probs)
