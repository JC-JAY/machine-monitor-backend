import numpy as np

def generate_vibration(freq=50, sampling_rate=1000, duration=1):
    t = np.linspace(0, duration, sampling_rate * duration)
    signal = np.sin(2 * np.pi * freq * t)

    noise = np.random.normal(0, 0.2, signal.shape)
    return (signal + noise).tolist()
