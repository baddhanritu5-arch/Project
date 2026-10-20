import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("Data/sensex_data.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())
print(data.describe())

plt.figure(figsize=(12, 6))

plt.plot(data["Date"], data["Close"])

plt.title("BSE Sensex Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")

plt.xticks(rotation=45)
plt.tight_layout()

#plt.show()
data["Date"] = pd.to_datetime(data["Date"])

data["Tomorrow_Close"] = data["Close"].shift(-1)

data["Trend"] = (data["Tomorrow_Close"] > data["Close"]).astype(int)

data = data.dropna()

print(data.head())
print(data[["Close", "Tomorrow_Close", "Trend"]].head())
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
data = pd.read_csv("Data/sensex_data.csv")

# Convert Date column
data["Date"] = pd.to_datetime(data["Date"])

# Create target
data["Tomorrow_Close"] = data["Close"].shift(-1)

data["Trend"] = (
    data["Tomorrow_Close"] > data["Close"]
).astype(int)

# Remove last row
data = data.dropna()

# Features
X = data[["Open", "High", "Low", "Close"]]

# Target
y = data["Trend"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions))