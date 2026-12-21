import os  
import numpy as np 
import cv2 
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense 
from tensorflow.keras.models import Model

if not os.path.exists("data"):
    print("📂 'data' folder not found. Creating it now...")
    os.makedirs("data")

is_init = False
size = -1
label = []
dictionary = {}
c = 0

print("🔍 Searching for .npy files in the 'data' folder...")
for file in os.listdir("data"):
    if file.endswith(".npy") and not file.startswith("labels"):  
        if not is_init:
            is_init = True 
            X = np.load(os.path.join("data", file))
            size = X.shape[0]
            y = np.array([file.split('.')[0]] * size).reshape(-1,1)
        else:
            X = np.concatenate((X, np.load(os.path.join("data", file))))
            y = np.concatenate((y, np.array([file.split('.')[0]] * size).reshape(-1,1)))

        label.append(file.split('.')[0])
        dictionary[file.split('.')[0]] = c  
        c += 1

if not is_init:
    print("❌ No .npy files found in 'data' folder! Make sure you've collected data before training.")
    exit()

for i in range(y.shape[0]):
    y[i, 0] = dictionary[y[i, 0]]
y = np.array(y, dtype="int32")
y = to_categorical(y)

cnt = np.arange(X.shape[0])
np.random.shuffle(cnt)
X, y = X[cnt], y[cnt]

print("🧠 Creating the model...")
ip = Input(shape=(X.shape[1],))
m = Dense(512, activation="relu")(ip)
m = Dense(256, activation="relu")(m)
op = Dense(y.shape[1], activation="softmax")(m)
model = Model(inputs=ip, outputs=op)

model.compile(optimizer='rmsprop', loss="categorical_crossentropy", metrics=['accuracy'])

print("🚀 Training started... This may take some time.")
model.fit(X, y, epochs=100)

print("✅ Training completed! Saving model...")
# Save weights as plain NumPy arrays (avoids Keras .h5 saving issues on newer versions)
weights = {}
for n, layer in enumerate([l for l in model.layers if l.get_weights()]):
    kernel, bias = layer.get_weights()
    weights[f"kernel_{n}"] = kernel
    weights[f"bias_{n}"] = bias
np.savez("model_weights.npz", **weights)
np.save("labels.npy", np.array(label))
print("✅ Weights saved as 'model_weights.npz'")
print("✅ Labels saved as 'labels.npy'")
print("🎉 Done! Now run: python export_model.py")
