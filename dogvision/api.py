"""FastAPI inference service for DogVision optimized models."""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from typing import List, Tuple
import io
import os
import numpy as np
from PIL import Image
import tensorflow as tf

from .data import load_class_names_from_csv

# optional ONNX runtime
try:
    import onnxruntime as ort
    _HAS_ONNXRUNTIME = True
except Exception:
    ort = None
    _HAS_ONNXRUNTIME = False

app = FastAPI(title="DogVision Inference")

# Try to find optimized model paths via env
TFLITE_MODEL_PATH = os.environ.get("TFLITE_MODEL_PATH", "models/exports/model-tflite-int8.tflite")
ONNX_MODEL_PATH = os.environ.get("ONNX_MODEL_PATH", "models/exports/model.onnx")
KERAS_MODEL_PATH = os.environ.get("KERAS_MODEL_PATH", "models/final.h5")

interpreter = None
onnx_session = None
keras_model = None
input_size = 224
class_names = None
# mobileNetV2 dog detector
dog_detector = None


def load_class_names_from_labels(labels_csv: str):
    try:
        class_names = load_class_names_from_csv(labels_csv)
        return class_names.tolist()
    except Exception as e:
        print(f"Failed to load class names from '{labels_csv}': {e}")
        return None


def load_models():
    global interpreter, onnx_session, keras_model, class_names, dog_detector
    # load class names if labels.csv available in working dir
    labels_csv = os.environ.get("LABELS_CSV", "labels.csv")
    if os.path.exists(labels_csv):
        class_names = load_class_names_from_labels(labels_csv)

    # try TFLite first
    if os.path.exists(TFLITE_MODEL_PATH):
        try:
            interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
            interpreter.allocate_tensors()
            print("Loaded TFLite model:", TFLITE_MODEL_PATH)
        except Exception as e:
            print("Failed to load TFLite model:", e)

    # try ONNX
    if _HAS_ONNXRUNTIME and os.path.exists(ONNX_MODEL_PATH):
        try:
            onnx_session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
            print("Loaded ONNX model:", ONNX_MODEL_PATH)
        except Exception as e:
            print("Failed to load ONNX model:", e)

    # fallback to Keras
    if os.path.exists(KERAS_MODEL_PATH):
        try:
            keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)
            print("Loaded Keras model:", KERAS_MODEL_PATH)
        except Exception as e:
            print("Failed to load Keras model:", e)

    # load a small ImageNet-based dog detector (MobileNetV2) for quick dog/no-dog check
    try:
        dog_detector = tf.keras.applications.MobileNetV2(weights="imagenet")
        print("Loaded MobileNetV2 dog detector")
    except Exception as e:
        print("Failed to load dog detector:", e)


def validate_image_bytes(image_bytes: bytes) -> Image.Image:
    """Basic image validation: ensure openable, RGB, minimum size and not overly blurry.

    This also performs a lightweight dog/no-dog check using an ImageNet MobileNetV2.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()  # verify integrity
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if image.width < 64 or image.height < 64:
        raise HTTPException(status_code=400, detail="Image too small (min 64x64)")

    # simple sharpness check: variance of Laplacian via numpy gradients
    gray = np.array(image.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(gray)
    lap = gx * gx + gy * gy
    variance = lap.var()
    if variance < 10.0:
        raise HTTPException(status_code=400, detail="Image appears too blurry or low-detail")

    # dog detector: use pretrained MobileNetV2 on ImageNet and check top-1 label for dog
    global dog_detector
    try:
        if dog_detector is not None:
            x = image.resize((224, 224))
            arr = tf.keras.preprocessing.image.img_to_array(x)
            arr = np.expand_dims(arr, axis=0)
            arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
            preds = dog_detector.predict(arr)
            decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=3)[0]
            # if any top-3 label contains 'dog' then accept
            is_dog = any(("dog" in label.lower() or "wolf" in label.lower() or "hound" in label.lower()) for (_, label, _) in decoded)
            if not is_dog:
                raise HTTPException(status_code=400, detail="Image does not appear to contain a dog")
    except HTTPException:
        raise
    except Exception:
        # if dog detector failed for any reason, skip strict dog check
        pass

    return image


def preprocess_for_model(image: Image.Image, size: int = 224) -> np.ndarray:
    img = image.resize((size, size))
    arr = np.array(img).astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_with_tflite(interpreter, input_arr: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    # handle input scaling if required
    tensor = input_arr.astype(np.float32)
    # if input type is int8, scale
    if input_details[0]['dtype'] == np.int8:
        scale, zero_point = input_details[0]['quantization']
        if scale:
            tensor = (tensor / scale + zero_point).astype(np.int8)

    interpreter.set_tensor(input_details[0]['index'], tensor)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]['index'])
    # dequantize if needed
    if output_details[0]['dtype'] == np.int8:
        o_scale, o_zero = output_details[0]['quantization']
        if o_scale:
            out = (out.astype(np.float32) - o_zero) * o_scale
    return out


def predict_with_onnx(session, input_arr: np.ndarray) -> np.ndarray:
    # Assumes a single input and single output
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    inp = input_arr.astype(np.float32)
    out = session.run([output_name], {input_name: inp})
    return np.asarray(out[0])


def topk_from_probs(probs: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
    probs = probs.flatten()
    idxs = probs.argsort()[-k:][::-1]
    names = class_names if class_names is not None else [str(i) for i in range(len(probs))]
    return [(names[i], float(probs[i])) for i in idxs]


@app.on_event("startup")
def startup_event():
    load_models()


@app.get("/", response_class=HTMLResponse)
def root():
    html = """
    <html>
      <body>
        <h2>DogVision Inference</h2>
        <form action="/predict" enctype="multipart/form-data" method="post">
        <input name="file" type="file">
        <input type="submit">
        </form>
      </body>
    </html>
    """
    return HTMLResponse(content=html)


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5):
    contents = await file.read()
    # basic validation
    image = validate_image_bytes(contents)
    inp = preprocess_for_model(image, size=input_size)

    # prefer TFLite -> ONNX -> Keras
    if interpreter is not None:
        probs = predict_with_tflite(interpreter, inp)
    elif _HAS_ONNXRUNTIME and onnx_session is not None:
        probs = predict_with_onnx(onnx_session, inp)
    elif keras_model is not None:
        probs = keras_model.predict(inp)
    else:
        raise HTTPException(status_code=500, detail="No model loaded on server")

    preds = topk_from_probs(probs, k=top_k)
    return JSONResponse(content={"predictions": [{"breed": b, "score": s} for b, s in preds]})


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("dogvision.api:app", host=host, port=port, log_level="info")
