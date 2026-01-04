import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("network_load_data.csv")

# Convert Load labels to numbers
encoder = LabelEncoder()
data["Load"] = encoder.fit_transform(data["Load"])

# Features & Target
X = data[["Packet_Rate", "Bandwidth", "Delay"]]
y = data["Load"]

# Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train ML Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Test Model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Test with new network data
new_input = pd.DataFrame(
    [[850, 70, 250]],
    columns=["Packet_Rate", "Bandwidth", "Delay"]
)
predicted_load = model.predict(new_input)

print("Predicted Network Status:",
      encoder.inverse_transform(predicted_load)[0])
