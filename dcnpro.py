import numpy as np
import pandas as pd

# Generate random network data
np.random.seed(42)

data_size = 300

packet_rate = np.random.randint(50, 1000, data_size)
bandwidth = np.random.randint(1, 100, data_size)
delay = np.random.randint(1, 300, data_size)

load = []
for i in range(data_size):
    if packet_rate[i] < 300 and delay[i] < 100:
        load.append("Low")
    elif packet_rate[i] < 700:
        load.append("Medium")
    else:
        load.append("High")

# Create DataFrame
df = pd.DataFrame({
    "Packet_Rate": packet_rate,
    "Bandwidth": bandwidth,
    "Delay": delay,
    "Load": load
})

# Save dataset
df.to_csv("network_load_data.csv", index=False)

print("Dataset created successfully!")
print(df.head())
