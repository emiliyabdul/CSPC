import os
import pandas as pd

os.makedirs("results", exist_ok=True)

events = pd.read_csv("results/events.csv")

lines = []
for _, row in events.iterrows():
    lines.append(f"{row['record']}")
    lines.append(f"  P arrived at {row['tP (s)']:.2f} s and S at {row['tS (s)']:.2f} s, "f"a delay of {row['S-P (s)']:.2f} s.")
    lines.append(f"  That puts the earthquake {row['R (km)']:.1f} km away, "f"with an origin time of {row['origin (s)']:.2f} s.")
    lines.append(f"  Peak ground velocity was {row['PGV (cm/s)']:.4f} cm/s, "f"giving a magnitude of {row['M']:.2f}.")
    lines.append("")

closer = events.loc[events["R (km)"].idxmin(), "record"]
stronger = events.loc[events["M"].idxmax(), "record"]

# distance comes from the S - P delay, magnitude from the peak velocity corrected for it
lines.append(f"Closer: {closer}")
lines.append(f"Stronger: {stronger}")

with open("results/report.txt", "w") as out:
    out.write("\n".join(lines) + "\n")

print("\n".join(lines))
