import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import datetime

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

# CSV log file
log_file = "live_network_log.csv"
pd.DataFrame(columns=["Time", "Packet_Rate", "Bandwidth", "Delay", "Load"]).to_csv(log_file, index=False)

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

ax1.set_title("Real-Time Network Parameters")
ax1.set_xlabel("Time")
ax1.set_ylabel("Value")
ax1.legend()

# Live text display
live_text = ax1.text(
    0.02, 0.95, "",
    transform=ax1.transAxes,
    fontsize=10,
    bbox=dict(facecolor="white", alpha=0.8)
)

# Bar plot
ax2.set_title("Predicted Network Load")
ax2.set_ylim(0, 1)

def update(frame):
    # Simulated live data
    packet_rate = np.random.randint(50, 1000)
    bandwidth = np.random.randint(10, 100)
    delay = np.random.randint(20, 300)

    load_class = model.predict([[packet_rate, bandwidth, delay]])[0]
    load_label = encoder.inverse_transform([load_class])[0]
    advice = optimization_advice(load_label)

    # Append data
    packet_rates.append(packet_rate)
    bandwidths.append(bandwidth)
    delays.append(delay)

    packet_rates[:] = packet_rates[-20:]
    bandwidths[:] = bandwidths[-20:]
    delays[:] = delays[-20:]

    t = range(len(packet_rates))

    # Update plots
    line1.set_data(t, packet_rates)
    line2.set_data(t, bandwidths)
    line3.set_data(t, delays)

    ax1.set_xlim(0, len(t))
    ax1.set_ylim(0, max(packet_rates + bandwidths + delays) + 50)

    # Live numeric display
    live_text.set_text(
        f"Packet Rate : {packet_rate} packets/sec\n"
        f"Bandwidth   : {bandwidth} Mbps\n"
        f"Delay       : {delay} ms"
    )

    # Load bar
    ax2.clear()
    ax2.set_title("Predicted Network Load")
    ax2.bar(["Load"], [1], color=load_colors[load_class])
    ax2.text(0, 0.6, load_label, ha="center", fontsize=16)
    ax2.text(0, 0.3, advice, ha="center", fontsize=10)

    # ALERT
    if load_label == "High":
        ax2.text(0, 0.1, "⚠ CONGESTION ALERT!", ha="center", color="red", fontsize=12)

    # Save to CSV
    log_data = {
        "Time": datetime.datetime.now().strftime("%H:%M:%S"),
        "Packet_Rate": packet_rate,
        "Bandwidth": bandwidth,
        "Delay": delay,
        "Load": load_label
    }
    pd.DataFrame([log_data]).to_csv(log_file, mode="a", header=False, index=False)

    return line1, line2, line3

ani = FuncAnimation(fig, update, interval=1000)
plt.tight_layout()
plt.show()
