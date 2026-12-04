import os
import numpy as np
import pandas as pd

LOCUT = 0.5     # Hz, below this sits the microseism
HICUT = 10.0    # Hz, above this the earthquake adds almost nothing
WIN = 0.5       # s, envelope window
PLEVEL = 0.05   # fraction of the Z envelope maximum that counts as the P onset
SLEVEL = 0.10   # fraction of the horizontal envelope maximum that counts as the S onset
VP = 6.2        # km/s
VS = 3.6        # km/s

os.makedirs("results", exist_ok=True)

records = ["data/seismogram_A.csv", "data/seismogram_B.csv"]


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, win):
    w = max(int(win * fs), 1)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csvFile):
    d = pd.read_csv(csvFile)
    t = d["time_s"].to_numpy()
    Z = d["Z"].to_numpy()
    N = d["N"].to_numpy()
    E = d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    # 3 - keep only the band where the earthquake is louder than the station noise
    cleanZ = bandpass(Z, fs, LOCUT, HICUT)
    cleanH = np.sqrt(bandpass(N, fs, LOCUT, HICUT) ** 2 + bandpass(E, fs, LOCUT, HICUT) ** 2)

    # 4
    envZ = envelope(cleanZ, fs, WIN)
    envH = envelope(cleanH, fs, WIN)

    # 5 - P is the first weak shaking on Z, S the later strong one on the horizontals
    tP = t[np.argmax(envZ > PLEVEL * envZ.max())]
    tS = t[np.argmax((t > tP + 2) & (envH > SLEVEL * envH.max()))]

    # 6
    R = (tS - tP) / (1 / VS - 1 / VP)
    origin = tP - R / VP

    # 8 - PGV is read off the raw record, the filter would shave the peak
    PGV = np.sqrt(N ** 2 + E ** 2).max() * 100
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {"record": os.path.basename(csvFile), "tP (s)": tP, "tS (s)": tS, "S-P (s)": tS - tP, "R (km)": R, "origin (s)": origin, "PGV (cm/s)": PGV, "M": M}


# the same function, untouched, meets both records
events = pd.DataFrame([analyse(f) for f in records])
events.to_csv("results/events.csv", index=False)
print(events.round(3).to_string(index=False))
