from fastapi import FastAPI
from simulator import generate_vibration
from vibration import dominant_frequency
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()


import numpy as np

def compute_fft(signal, fs):
    N = 1024  # power of 2
    signal = signal[:N]

    fft = np.abs(np.fft.fft(signal))
    freqs = np.fft.fftfreq(N, 1 / fs)

    return fft[:N // 2], freqs[:N // 2]


def detect_fault(fft, freqs):
    peak_index = np.argmax(fft)
    peak_freq = abs(freqs[peak_index])

    if peak_freq > 120:
        return peak_freq, "BEARING FAULT", "CRITICAL"
    elif peak_freq > 60:
        return peak_freq, "IMBALANCE", "WARNING"
    elif peak_freq > 30:
        return peak_freq, "MISALIGNMENT", "WARNING"
    else:
        return peak_freq, "NORMAL", "NORMAL"
frequency_history = []
MAX_HISTORY = 20

from joblib import load
import numpy as np

model = load("vibration_model.joblib")


# @app.get("/analyze")
# def analyze():
#     fs = 1000
#     samples = generate_vibration(freq=140)

#     fft, freqs = compute_fft(np.array(samples), fs)
#     peak_freq, fault, health = detect_fault(fft, freqs)

#     # Store history
#     frequency_history.append(peak_freq)
#     if len(frequency_history) > MAX_HISTORY:
#         frequency_history.pop(0)

#     # Trend calculation
#     trend = "STABLE"
#     risk = "LOW"

#     if len(frequency_history) >= 5:
#         slope = frequency_history[-1] - frequency_history[0]

#         if slope > 20:
#             trend = "RISING FAST"
#             risk = "HIGH"
#         elif slope > 10:
#             trend = "RISING"
#             risk = "MEDIUM"

#     return {
#         "frequency": round(peak_freq, 2),
#         "health": health,
#         "fault": fault,
#         "trend": trend,
#         "risk": risk,
#         "history": frequency_history,
#         "fft": fft.tolist()
#     }

# @app.get("/analyze")
# def analyze():
#     samples = generate_vibration(freq=80)
#     samples = np.array(samples)

#     # Feature extraction
#     dominant_freq = dominant_frequency(samples, 1000)
#     rms = np.sqrt(np.mean(samples ** 2))
#     variance = np.var(samples)

#     features = np.array([[dominant_freq, rms, variance]])

#     risk = model.predict(features)[0]

#     return {
#         "frequency": round(dominant_freq, 2),
#         "rms": round(rms, 4),
#         "variance": round(variance, 6),
#         "risk": risk
#     }


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*","https://machine-monitor-backend.onrender.com/analyze" ],  # allow all origins (OK for demo)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# @app.get("/analyze")
# def analyze():
#     samples = generate_vibration(freq=80)  # simulated
#     fft = np.abs(np.fft.rfft(samples))
#     freqs = np.fft.rfftfreq(len(samples), 1 / 1000)

#     dominant_freq = freqs[np.argmax(fft)]
#     high_freq_energy = np.sum(fft[freqs > 200])

#     # ----- FAULT CLASSIFICATION -----
#     if dominant_freq < 30:
#         fault = "NORMAL"
#         risk = "LOW"
#     elif dominant_freq < 70:
#         fault = "IMBALANCE"
#         risk = "MEDIUM"
#     elif dominant_freq < 120:
#         fault = "MISALIGNMENT"
#         risk = "MEDIUM"
#     elif high_freq_energy > 100:
#         fault = "BEARING FAULT"
#         risk = "HIGH"
#     else:
#         fault = "UNKNOWN"
#         risk = "LOW"

#     return {
#         "frequency": round(float(dominant_freq), 2),
#         "health": "CRITICAL" if risk == "HIGH" else "WARNING" if risk == "MEDIUM" else "NORMAL",
#         "fault": fault,
#         "risk": risk,
#         "fft": fft[:64].tolist(),
#         "signal": samples[:128],
#         "trend": "Increasing" if risk != "LOW" else "Stable"
#     }
from fastapi import Query
import numpy as np

@app.get("/analyze")
def analyze(machine: str = Query("Motor-1")):
    # ---------------- MACHINE PROFILES ----------------
    machine_profiles = {
        "Motor-1": 80,
        "Pump-2": 120,
        "Fan-3": 160,
    }

    base_freq = machine_profiles.get(machine, 80)

    # Simulated vibration (no sensor yet)
    samples = generate_vibration(freq=base_freq)

    # FFT
    fft = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), 1 / 1000)

    dominant_freq = freqs[np.argmax(fft)]
    high_freq_energy = np.sum(fft[freqs > 200])

    # ---------------- FAULT CLASSIFICATION ----------------
    if dominant_freq < 30:
        fault = "NORMAL"
        risk = "LOW"
    elif dominant_freq < 70:
        fault = "IMBALANCE"
        risk = "MEDIUM"
    elif dominant_freq < 120:
        fault = "MISALIGNMENT"
        risk = "MEDIUM"
    elif high_freq_energy > 100:
        fault = "BEARING FAULT"
        risk = "HIGH"
    else:
        fault = "UNKNOWN"
        risk = "LOW"

    # ---------------- HEALTH ----------------
    health = (
        "CRITICAL" if risk == "HIGH"
        else "WARNING" if risk == "MEDIUM"
        else "NORMAL"
    )

# ---------------- ANOMALY HEATMAP ----------------
    band_size = 5  # frequency bins per band
    heatmap = []

    for i in range(0, len(fft[:64]), band_size):
        band_energy = np.mean(fft[i:i + band_size])
        heatmap.append(round(float(band_energy), 2))

    # Normalize heatmap (0–1)
    max_energy = max(heatmap) if max(heatmap) > 0 else 1
    heatmap = [round(h / max_energy, 2) for h in heatmap]

    # return {
    #     "machine": machine,
    #     "frequency": round(float(dominant_freq), 2),
    #     "health": health,
    #     "fault": fault,
    #     "risk": risk,
    #     "fft": fft[:64].tolist(),
    #     "signal": samples[:128],
    #     "trend": "Increasing" if risk != "LOW" else "Stable"
    # }
    return {
    "machine": machine,
    "frequency": round(float(dominant_freq), 2),
    "health": health,
    "fault": fault,
    "risk": risk,
    "fft": fft[:64].tolist(),
    "signal": samples[:128],
    "heatmap": heatmap,   # 🔥 NEW
    "trend": "Increasing" if risk != "LOW" else "Stable"
}

