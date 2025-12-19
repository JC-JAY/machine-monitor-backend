import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from joblib import dump

# ----- Fake training data (replace later with real sensor data) -----

# Features: [dominant_freq, rms, variance]
X = []
y = []

for _ in range(500):
    freq = np.random.uniform(20, 80)
    X.append([freq, 0.2, 0.01])
    y.append("LOW")

for _ in range(500):
    freq = np.random.uniform(80, 150)
    X.append([freq, 0.6, 0.05])
    y.append("MEDIUM")

for _ in range(500):
    freq = np.random.uniform(150, 300)
    X.append([freq, 1.2, 0.2])
    y.append("HIGH")

X = np.array(X)
y = np.array(y)

# ----- Train model -----
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X, y)

# ----- Save model -----
dump(model, "vibration_model.joblib")

print("✅ ML model trained and saved")
