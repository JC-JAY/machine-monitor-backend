import numpy as np

def dominant_frequency(signal, sampling_rate):
    fft = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(fft), 1 / sampling_rate)
    magnitude = np.abs(fft)

    return abs(freqs[magnitude.argmax()])
