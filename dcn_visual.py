import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
df = pd.read_csv("network_load_data.csv")

# Numeric mapping
load_map = {"Low": 0, "Medium": 1, "High": 2}
df["Load_Num"] = df["Load"].map(load_map)

# Smooth Y spread
np.random.seed(10)
df["Y_Smooth"] = df["Load_Num"] + np.random.normal(0, 0.06, len(df))

# Bubble size from bandwidth
sizes = df["Bandwidth"] * 2.5

# Color from packet rate
colors = df["Packet_Rate"]

# Average packet rate per load (SINGLE number per load)
avg_low = int(df[df["Load"] == "Low"]["Packet_Rate"].mean())
avg_medium = int(df[df["Load"] == "Medium"]["Packet_Rate"].mean())
avg_high = int(df[df["Load"] == "High"]["Packet_Rate"].mean())

plt.figure(figsize=(13, 6))

scatter = plt.scatter(
    df["Packet_Rate"],
    df["Y_Smooth"],
    s=sizes,
    c=colors,
    cmap="plasma",
    alpha=0.75,
    edgecolor="black"
)

plt.yticks([0, 1, 2], ["Low Load", "Medium Load", "High Load"])
plt.xlabel("Packet Rate (packets/sec)")
plt.ylabel("Network Load Level")
plt.title("ML-Based Network Load Monitoring Visualization")

plt.grid(axis="x", linestyle="--", alpha=0.35)
plt.grid(axis="y", linestyle=":", alpha=0.3)

# Colorbar
cbar = plt.colorbar(scatter)
cbar.set_label("Packet Rate Intensity")

# Display ONE packet number per load level
plt.text(avg_low, 0, f"{avg_low} packets/sec",
         fontsize=10, ha="center", va="center",
         bbox=dict(facecolor="white", alpha=0.8))

plt.text(avg_medium, 1, f"{avg_medium} packets/sec",
         fontsize=10, ha="center", va="center",
         bbox=dict(facecolor="white", alpha=0.8))

plt.text(avg_high, 2, f"{avg_high} packets/sec",
         fontsize=10, ha="center", va="center",
         bbox=dict(facecolor="white", alpha=0.8))

plt.tight_layout()
plt.show()
