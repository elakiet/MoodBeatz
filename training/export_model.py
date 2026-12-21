"""
Export the trained MoodBeatz model (model.h5 + labels.npy) to the web app.

Run this from your Python MoodBeatz folder AFTER data_training.py:
    python export_model.py        (writes to the website folder one level up)

It writes:
    <web folder>/model/model.json   (labels + layer sizes)
    <web folder>/model/weights.bin  (all weights as float32)
"""
import json
import os
import sys

import numpy as np
from keras.models import load_model

web_dir = sys.argv[1] if len(sys.argv) > 1 else ".."
out_dir = os.path.join(web_dir, "model")
os.makedirs(out_dir, exist_ok=True)

model = load_model("model.h5")
labels = [str(l) for l in np.load("labels.npy")]

dense_layers = [l for l in model.layers if l.get_weights()]
layers, blobs = [], []
for i, layer in enumerate(dense_layers):
    kernel, bias = layer.get_weights()
    act = "softmax" if i == len(dense_layers) - 1 else "relu"
    layers.append({"in": int(kernel.shape[0]), "out": int(kernel.shape[1]), "act": act})
    blobs += [kernel.astype("<f4").tobytes(), bias.astype("<f4").tobytes()]

if layers[-1]["out"] != len(labels):
    sys.exit(f"Model has {layers[-1]['out']} outputs but labels.npy has {len(labels)} labels.")

with open(os.path.join(out_dir, "weights.bin"), "wb") as f:
    f.write(b"".join(blobs))
with open(os.path.join(out_dir, "model.json"), "w") as f:
    json.dump({"labels": labels, "layers": layers}, f)

# quick self-check: the exported weights must give the same predictions as Keras
x = np.random.default_rng(0).normal(0, 0.05, (4, layers[0]["in"])).astype("float32")
h = x
for layer, meta in zip(dense_layers, layers):
    k, b = layer.get_weights()
    h = h @ k + b
    h = np.maximum(h, 0) if meta["act"] == "relu" else np.exp(h - h.max(1, keepdims=True))
h = h / h.sum(1, keepdims=True)
diff = float(np.abs(h - model.predict(x, verbose=0)).max())

print(f"Exported {len(labels)} moods: {', '.join(labels)}")
print(f"Saved to {out_dir}  (check difference vs Keras: {diff:.2e})")
