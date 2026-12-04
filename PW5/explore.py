import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

LOCUT = 0.5     # Hz, below this sits the microseism, chosen from the quiet spectrum in 2b
HICUT = 10.0    # Hz, above this the earthquake adds almost nothing
WIN = 0.5       # s, envelope window, chosen in 4
PLEVEL = 0.05   # fraction of the Z envelope maximum that counts as the P onset
SLEVEL = 0.10   # fraction of the horizontal envelope maximum that counts as the S onset
VP = 6.2        # km/s
VS = 3.6        # km/s

os.makedirs("results", exist_ok=True)

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0    # np.abs(f) kills both sides of the spectrum
    return np.fft.ifft(X).real


def envelope(x, fs, win):
    w = max(int(win * fs), 1)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

def spectrum(x, fs):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    amp = np.abs(X) / len(x) * 2
    keep = f > 0                                # the negative half is the mirror image
    return f[keep], amp[keep]

# 1
d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1 / (t[1] - t[0])

# print(f"{len(t)} samples, fs = {fs:.1f} Hz, record length {t[-1]:.1f} s")
# print(f"Peak |Z| {np.abs(Z).max()*1000:.4f} mm/s, |N| {np.abs(N).max()*1000:.4f}, |E| {np.abs(E).max()*1000:.4f}")
# print(f"Quiet standard deviation on Z (first 60 s): {Z[t < 60].std()*1000:.6f} mm/s")

fig1, chans = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

for ax, x, label, colour in zip(chans, [Z, N, E], ["Z", "N", "E"], ["blue", "green", "orange"]):
    ax.plot(t, x * 1000, color=colour, linewidth=0.5)
    ax.set_ylabel(f"{label} (mm/s)")
    ax.grid(True, linestyle=":", alpha=0.3)

chans[0].set_title("Seismogram A, three channels")
chans[2].set_xlabel("time (s)")

fig1.tight_layout()
fig1.savefig("results/S1_channels.png")

fig2, quiet = plt.subplots(figsize=(9, 3.5))

quiet.plot(t[t < 60], Z[t < 60] * 1000, color="blue", linewidth=0.6)
quiet.set(title="First 60 s of Z, before the earthquake", xlabel="time (s)", ylabel="Z (mm/s)")
quiet.grid(True, linestyle=":", alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/S1_quiet.png")

# 2a - the index says which array slot, fftfreq says which physical frequency
Zfft = np.fft.fft(Z)
freq = np.fft.fftfreq(len(Z), 1 / fs)
ampAll = np.abs(Zfft) / len(Z) * 2

fig3, (byIndex, byFreq) = plt.subplots(1, 2, figsize=(11, 4))

byIndex.plot(np.arange(len(Z)), ampAll, color="blue", linewidth=0.5)
byIndex.set(title="FFT of Z against array index", xlabel="index", ylabel="amplitude (m/s)")
byIndex.grid(True, linestyle=":", alpha=0.3)

byFreq.plot(freq, ampAll, color="green", linewidth=0.5)
byFreq.set(title="FFT of Z against fftfreq", xlabel="frequency (Hz)", ylabel="amplitude (m/s)")
byFreq.grid(True, linestyle=":", alpha=0.3)

fig3.tight_layout()
fig3.savefig("results/S2_spectrum.png")

# 2b - the first 60 s carry no earthquake, so that spectrum is the station's own noise
fQuiet, aQuiet = spectrum(Z[t < 60], fs)
fFull, aFull = spectrum(Z, fs)

bandRows = []
for lo, hi in [(0.01, 0.1), (0.1, 0.5), (0.5, 2.0), (2.0, 10.0), (10.0, 50.0)]:
    inQuiet = (fQuiet >= lo) & (fQuiet < hi)
    inFull = (fFull >= lo) & (fFull < hi)
    bandRows.append({"band (Hz)": f"{lo}-{hi}",
                     "quiet amp": aQuiet[inQuiet].mean(),
                     "full amp": aFull[inFull].mean(),
                     "ratio": aFull[inFull].mean() / aQuiet[inQuiet].mean()})

bandTable = pd.DataFrame(bandRows)
# print(bandTable.to_string(index=False))
# print(f"Loudest quiet frequency: {fQuiet[aQuiet.argmax()]:.3f} Hz")

fig4, loglog = plt.subplots(figsize=(7, 4.5))

loglog.loglog(fFull, aFull, color="green", linewidth=0.5, label="whole record")
loglog.loglog(fQuiet, aQuiet, color="blue", linewidth=0.5, label="quiet first 60 s")
loglog.axvline(LOCUT, linestyle="--", color="red")
loglog.axvline(HICUT, linestyle="--", color="red", label="filter band")
loglog.set(title="Spectrum of Z, quiet part against whole record",
           xlabel="frequency (Hz)", ylabel="amplitude (m/s)")
loglog.grid(True, which="both", linestyle=":", alpha=0.3)
loglog.legend()

fig4.tight_layout()
fig4.savefig("results/S2_loglog.png")

# 3a - the filter only works if the round trip loses nothing but the band we delete
roundTrip = np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)
# print(f"ifft(fft(Z)) == Z: {roundTrip}")

# 3b
cleanZ = bandpass(Z, fs, LOCUT, HICUT)
cleanN = bandpass(N, fs, LOCUT, HICUT)
cleanE = bandpass(E, fs, LOCUT, HICUT)

# print(f"Quiet std on Z before {Z[t < 60].std():.3e}, after {cleanZ[t < 60].std():.3e} m/s")

# 3c
removed = Z - cleanZ

fig5, cut = plt.subplots(figsize=(9, 3.5))

cut.plot(t, removed * 1000, color="red", linewidth=0.5)
cut.set(title="Z - clean, what the band-pass threw away",xlabel="time (s)", ylabel="removed (mm/s)")
cut.grid(True, linestyle=":", alpha=0.3)

fig5.tight_layout()
fig5.savefig("results/S3_removed.png")

# 4 - the moving average of |x| forgets the sign and keeps only how hard the ground shakes
envZ = envelope(cleanZ, fs, WIN)
cleanH = np.sqrt(cleanN ** 2 + cleanE ** 2)
envH = envelope(cleanH, fs, WIN)

fig6, windows = plt.subplots(figsize=(10, 4))

for w, colour in zip([0.05, 0.5, 5.0], ["orange", "blue", "green"]):
    windows.plot(t, envelope(cleanZ, fs, w) * 1000, color=colour, linewidth=0.8, label=f"{w} s")

windows.set(title="Envelope of the filtered Z for three window lengths", xlabel="time (s)", ylabel="envelope (mm/s)")
windows.grid(True, linestyle=":", alpha=0.3)
windows.legend()

fig6.tight_layout()
fig6.savefig("results/S4_windows.png")

# print(f"Envelope maximum: 0.05 s {envelope(cleanZ, fs, 0.05).max():.3e}, "f"0.5 s {envZ.max():.3e}, 5 s {envelope(cleanZ, fs, 5.0).max():.3e} m/s")

# 5 - the arrival is where the shaking starts, the maximum comes later
iP = np.argmax(envZ > PLEVEL * envZ.max())
tP = t[iP]

afterP = (t > tP + 2) & (envH > SLEVEL * envH.max())    # the 2 s gap keeps P out of the S pick
iS = np.argmax(afterP)
tS = t[iS]

peaks, _ = find_peaks(envH, distance=int(5 * fs))
tPeak = t[peaks[np.argmax(envH[peaks])]]

# print(f"tP = {tP:.2f} s, tS = {tS:.2f} s, S - P = {tS - tP:.2f} s")
# print(f"Horizontal envelope peaks at {tPeak:.2f} s, {tPeak - tS:.2f} s after tS")

fig7, picks = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

for ax, x, label, colour in zip(picks, [cleanZ, cleanN, cleanE], ["Z", "N", "E"],["blue", "green", "orange"]):
    ax.plot(t, x * 1000, color=colour, linewidth=0.5)
    ax.axvline(tP, linestyle="--", color="red")
    ax.axvline(tS, linestyle="--", color="black")
    ax.set_ylabel(f"{label} (mm/s)")
    ax.grid(True, linestyle=":", alpha=0.3)

picks[0].set_title(f"Filtered channels with tP = {tP:.1f} s (red) and tS = {tS:.1f} s (black)")
picks[2].set_xlabel("time (s)")

fig7.tight_layout()
fig7.savefig("results/S5_arrivals.png")

# 6 - both waves start together and travel the same road, so their delay measures its length
perSecond = 1 / (1 / VS - 1 / VP)       # km of distance bought by one second of S - P
R = (tS - tP) * perSecond
origin = tP - R / VP

# print(f"R = {R:.1f} km, 1 s of error on tS moves it by {perSecond:.2f} km")
# print(f"Origin time: {origin:.2f} s, R from the envelope maximum: {(tPeak - tP) * perSecond:.1f} km")

# 7 - one spectrum per short slice, so frequency and time are both kept
fSpec, tSpec, S = spectrogram(Z, fs=fs, nperseg=256)
upTo = fSpec <= 10

fig8, spec = plt.subplots(figsize=(10, 4))

mesh = spec.pcolormesh(tSpec, fSpec[upTo], 10 * np.log10(S[upTo]), cmap="viridis", shading="auto")
spec.axvline(tP, linestyle="--", color="red")
spec.axvline(tS, linestyle="--", color="black")
spec.set(title="Spectrogram of the raw Z channel", xlabel="time (s)", ylabel="frequency (Hz)")
fig8.colorbar(mesh, ax=spec, label="power (dB)")

fig8.tight_layout()
fig8.savefig("results/S7_spectrogram.png")

# 8 - PGV comes from the raw record, the filter would shave the peak off
PGV = np.sqrt(N ** 2 + E ** 2).max() * 100
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

summary = pd.DataFrame([{"tP (s)": tP, "tS (s)": tS, "S-P (s)": tS - tP, "R (km)": R,"origin (s)": origin, "PGV (cm/s)": PGV, "M": M}])
print(summary.round(3).to_string(index=False))
