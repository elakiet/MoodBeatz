"""
Export the trained MoodBeatz model to the website.

Run this from the training folder AFTER data_training.py:
    python export_model.py          (writes to the website folder one level up)

Reads:  model_weights.npz + labels.npy  (created by data_training.py)
Writes: ../model/model.json + ../model/weights.bin
"""
import json
import os
import sys

import numpy as np

web_dir = sys.argv[1] if len(sys.argv) > 1 else ".."
out_dir = os.path.join(web_dir, "model")
os.makedirs(out_dir, exist_ok=True)

w = np.load("model_weights.npz")
labels = [str(l) for l in np.load("labels.npy")]
n_layers = len([k for k in w.files if k.startswith("kernel_")])

layers, blobs = [], []
for i in range(n_layers):
    kernel, bias = w[f"kernel_{i}"], w[f"bias_{i}"]
    layers.append({"in": int(kernel.shape[0]), "out": int(kernel.shape[1]),
                   "act": "softmax" if i == n_layers - 1 else "relu"})
    blobs += [kernel.astype("<f4").tobytes(), bias.astype("<f4").tobytes()]

if layers[-1]["out"] != len(labels):
    sys.exit(f"Model has {layers[-1]['out']} outputs but labels.npy has {len(labels)} labels.")

with open(os.path.join(out_dir, "weights.bin"), "wb") as f:
    f.write(b"".join(blobs))
with open(os.path.join(out_dir, "model.json"), "w") as f:
    json.dump({"labels": labels, "layers": layers}, f)

print(f"✅ Exported {len(labels)} moods: {', '.join(labels)}")
print(f"✅ Saved to {os.path.abspath(out_dir)}")
