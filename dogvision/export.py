"""Model export, quantization and benchmarking utilities.

Provides:
- TFLite conversion (with post-training quantization)
- ONNX conversion (via tf2onnx when available)
- Latency/size/accuracy benchmarking for Keras, TFLite and ONNX runtimes
- Results table output (CSV + markdown)
"""
import os
import time
import tempfile
import numpy as np
import pandas as pd
import tensorflow as tf

from . import data, evaluate

try:
    import tf2onnx
    _HAS_TF2ONNX = True
except Exception:
    _HAS_TF2ONNX = False

try:
    import onnxruntime as ort
    _HAS_ONNXRUNTIME = True
except Exception:
    _HAS_ONNXRUNTIME = False


def _file_size(path: str) -> int:
    return os.path.getsize(path)


def representative_gen_from_files(filepaths, img_size=224, num_samples=100):
    def gen():
        for p in filepaths[:num_samples]:
            img = data.process_image(p, img_size)
            # converter expects a batch dimension and float32 numpy
            yield [np.expand_dims(img.numpy().astype(np.float32), axis=0)]
    return gen


def convert_to_tflite(model: tf.keras.Model, out_path: str, quantize: str = None, representative_data_gen=None):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize is None:
        tflite_model = converter.convert()
    elif quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
    elif quantize in ("full_integer", "int8"):
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if representative_data_gen is None:
            raise ValueError("Full integer quantization requires a representative_data_gen")
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_model = converter.convert()
    else:
        raise ValueError(f"Unknown quantize mode: {quantize}")

    with open(out_path, "wb") as f:
        f.write(tflite_model)
    return out_path


def benchmark_tflite(tflite_path: str, filepaths, batch_size=1, repeat=50, img_size=224):
    import time
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # run warmup
    sample = data.process_image(filepaths[0], img_size).numpy()
    inp = np.expand_dims(sample, axis=0).astype(np.float32)
    for _ in range(5):
        interpreter.set_tensor(input_details[0]['index'], inp)
        interpreter.invoke()

    times = []
    outputs = []
    n = min(len(filepaths), repeat)
    for i in range(n):
        img = data.process_image(filepaths[i % len(filepaths)], img_size).numpy()
        inp = np.expand_dims(img, axis=0).astype(np.float32)
        start = time.time()
        interpreter.set_tensor(input_details[0]['index'], inp)
        interpreter.invoke()
        end = time.time()
        times.append(end - start)
        out = interpreter.get_tensor(output_details[0]['index'])
        outputs.append(out.squeeze())

    avg_latency = float(np.mean(times))
    probs = np.vstack(outputs)
    return avg_latency, probs


def convert_to_onnx(model: tf.keras.Model, out_path: str, opset: int = 13):
    if not _HAS_TF2ONNX:
        raise RuntimeError("tf2onnx not installed")
    spec = (tf.TensorSpec(model.inputs[0].shape, tf.float32, name="input"),)
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=out_path)
    return out_path


def benchmark_onnx(onnx_path: str, filepaths, repeat=50, img_size=224):
    if not _HAS_ONNXRUNTIME:
        raise RuntimeError("onnxruntime not installed")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # warmup
    sample = data.process_image(filepaths[0], img_size).numpy()
    inp = np.expand_dims(sample, axis=0).astype(np.float32)
    for _ in range(5):
        _ = sess.run([output_name], {input_name: inp})

    times = []
    outputs = []
    n = min(len(filepaths), repeat)
    for i in range(n):
        img = data.process_image(filepaths[i % len(filepaths)], img_size).numpy()
        inp = np.expand_dims(img, axis=0).astype(np.float32)
        start = time.time()
        out = sess.run([output_name], {input_name: inp})
        end = time.time()
        times.append(end - start)
        outputs.append(np.asarray(out[0]).squeeze())

    avg_latency = float(np.mean(times))
    probs = np.vstack(outputs)
    return avg_latency, probs


def export_and_benchmark(model: tf.keras.Model, val_filepaths, val_labels_onehot, out_dir: str, batch_size=1,
                         quantize_modes=(None, "dynamic", "int8"), tflite_img_size=224, onnx_opset=13):
    os.makedirs(out_dir, exist_ok=True)
    results = []

    # Baseline Keras model: latency and accuracy
    # measure Keras latency using predict on small batches
    def keras_latency(model, filepaths, repeat=50):
        # warmup
        x = np.expand_dims(data.process_image(filepaths[0], tflite_img_size).numpy(), axis=0)
        model.predict(x)
        times = []
        for i in range(min(len(filepaths), repeat)):
            inp = np.expand_dims(data.process_image(filepaths[i % len(filepaths)], tflite_img_size).numpy(), axis=0)
            t0 = time.time()
            _ = model.predict(inp)
            t1 = time.time()
            times.append(t1 - t0)
        return float(np.mean(times))

    keras_lat = keras_latency(model, val_filepaths)
    keras_probs = model.predict([data.process_image(p, tflite_img_size).numpy() for p in val_filepaths], batch_size=batch_size)
    keras_acc = evaluate.accuracy_from_probs(np.asarray(keras_probs), val_labels_onehot)
    baseline_size = None
    results.append({"format": "keras", "quant": None, "size_bytes": baseline_size, "latency_s": keras_lat, **({"accuracy": keras_acc} if isinstance(keras_acc, float) else keras_acc)})

    # TFLite conversions
    for qm in quantize_modes:
        tag = "tflite" + (f"-{qm}" if qm else "-float32")
        out_path = os.path.join(out_dir, f"model-{tag}.tflite")
        rep = None
        if qm in ("int8", "full_integer"):
            rep = representative_gen_from_files(val_filepaths, img_size=tflite_img_size, num_samples=100)
        try:
            convert_to_tflite(model, out_path, quantize=qm, representative_data_gen=rep)
            size = _file_size(out_path)
            lat, probs = benchmark_tflite(out_path, val_filepaths, batch_size=batch_size, repeat=50, img_size=tflite_img_size)
            acc = evaluate.accuracy_from_probs(probs, val_labels_onehot)
            results.append({"format": "tflite", "quant": qm, "size_bytes": size, "latency_s": lat, **({"accuracy": acc} if isinstance(acc, float) else acc)})
        except Exception as e:
            results.append({"format": "tflite", "quant": qm, "error": str(e)})

    # ONNX conversion & benchmark
    if _HAS_TF2ONNX and _HAS_ONNXRUNTIME:
        onnx_path = os.path.join(out_dir, "model.onnx")
        try:
            convert_to_onnx(model, onnx_path, opset=onnx_opset)
            size = _file_size(onnx_path)
            lat, probs = benchmark_onnx(onnx_path, val_filepaths, repeat=50, img_size=tflite_img_size)
            acc = evaluate.accuracy_from_probs(probs, val_labels_onehot)
            results.append({"format": "onnx", "size_bytes": size, "latency_s": lat, **({"accuracy": acc} if isinstance(acc, float) else acc)})
        except Exception as e:
            results.append({"format": "onnx", "error": str(e)})
    else:
        results.append({"format": "onnx", "error": "tf2onnx or onnxruntime not installed"})

    df = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "export_benchmarks.csv")
    md_path = os.path.join(out_dir, "export_benchmarks.md")
    df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))

    return df, csv_path, md_path
