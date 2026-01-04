import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Load dataset
df = pd.read_csv("network_load_data.csv")

# Encode labels
encoder = LabelEncoder()
df["Load_enc"] = encoder.fit_transform(df["Load"])

X = df[["Packet_Rate", "Bandwidth", "Delay"]]
y = df["Load_enc"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Storage for live data
packet_rates, bandwidths, delays = [], [], []

# Load colors
load_colors = {0: "green", 1: "orange", 2: "red"}

# Optimization advice
def optimization_advice(load):
    if load == "Low":
        return "No optimization needed"
    elif load == "Medium":
        return "Apply traffic balancing"
    else:
        return "Increase bandwidth / reduce traffic"

# Plot setup
plt.style.use("ggplot")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7))

# Line plots
line1, = ax1.plot([], [], label="Packet Rate")
line2, = ax1.plot([], [], label="Bandwidth")
line3, = ax1.plot([], [], label="Delay")

ax1.set_title("Network Parameters Over Time")
ax1.set_xlabel("Time")
ax1.set_ylabel("Value")
ax1.legend()

# Bar plot
ax2.set_title("Predicted Network Load")
ax2.set_ylim(0, 1)

def update(frame):
    packet_rate = np.random.randint(50, 1000)
    bandwidth = np.random.randint(10, 100)
    delay = np.random.randint(20, 300)

    load_class = model.predict([[packet_rate, bandwidth, delay]])[0]
    load_label = encoder.inverse_transform([load_class])[0]
    advice = optimization_advice(load_label)

    packet_rates.append(packet_rate)
    bandwidths.append(bandwidth)
    delays.append(delay)

    packet_rates[:] = packet_rates[-20:]
    bandwidths[:] = bandwidths[-20:]
    delays[:] = delays[-20:]

    t = range(len(packet_rates))

    line1.set_data(t, packet_rates)
    line2.set_data(t, bandwidths)
    line3.set_data(t, delays)

    ax1.set_xlim(0, len(t))
    ax1.set_ylim(0, max(packet_rates + bandwidths + delays) + 50)

    ax2.clear()
    ax2.set_title("Predicted Network Load")
    ax2.bar(["Load"], [1], color=load_colors[load_class])
    ax2.text(0, 0.6, f"{load_label}", ha="center", fontsize=16)
    ax2.text(0, 0.3, advice, ha="center", fontsize=10)

    return line1, line2, line3

ani = FuncAnimation(fig, update, interval=1000)
plt.tight_layout()
plt.show()
