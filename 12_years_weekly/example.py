import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

# Your example data
scaled_data = [10, 20, 30, 40, 50, 60]  # 6 weeks of data
lookback = 3

# Prepare training data (same as before)
X_train = []
y_train = []
for i in range(lookback, len(scaled_data)):
    X_train.append(scaled_data[i-lookback:i])
    y_train.append(scaled_data[i])

X_train = np.array(X_train)
y_train = np.array(y_train)

print("Training data:")
print("X_train:", X_train)
print("y_train:", y_train)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# PREDICTION: What comes after week 6?
last_sequence = scaled_data[-lookback:]  # Take last 3 values: [40, 50, 60]
X_pred = np.array([last_sequence])  # Shape it for prediction

print(f"\nLast sequence for prediction: {last_sequence}")

# Make prediction
next_week_prediction = model.predict(X_pred)[0]

print(f"Predicted value for week 7: {next_week_prediction}")