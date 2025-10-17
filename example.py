import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

# Your example data
scaled_data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 101, 102, 103, 111, 116, 100, 96, 110, 111, 90, 85, 130, 150, 100, 110, 105, 104, 200, 220, 190]  # 6 weeks of data
lookback = 3

# Prepare training data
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

# Make predictions on training data
y_train_pred = model.predict(X_train)

print(f"\nTraining predictions:")
print("Actual:", y_train)
print("Predicted:", y_train_pred)

# PREDICTION: What comes after week 6?
last_sequence = scaled_data[-lookback:]  # Take last 3 values: [40, 50, 60]
X_pred = np.array([last_sequence])
next_week_prediction = model.predict(X_pred)[0]

print(f"\nFuture prediction:")
print(f"Last sequence: {last_sequence}")
print(f"Predicted value for week 7: {next_week_prediction}")

# Plot training predictions
plt.figure(figsize=(12, 6))

# Plot actual data points
weeks_actual = range(len(scaled_data))
plt.plot(weeks_actual, scaled_data, 'bo-', label='Actual Data', linewidth=2, markersize=8)

# Plot training predictions (shifted by lookback)
weeks_pred = range(lookback, len(scaled_data))
plt.plot(weeks_pred, y_train_pred, 'ro-', label='Training Predictions', linewidth=2, markersize=8)

# Plot future prediction
future_week = len(scaled_data)
plt.plot(future_week, next_week_prediction, 'gs', label='Future Prediction', markersize=10, markerfacecolor='none', markeredgewidth=2)

# Add labels and legend
plt.xlabel('Week Index')
plt.ylabel('Scaled Price')
plt.title('Training Predictions vs Actual Data')
plt.legend()
plt.grid(True, alpha=0.3)

# Add annotations
for i, (actual, pred) in enumerate(zip(y_train, y_train_pred)):
    plt.annotate(f'Actual: {actual}\nPred: {pred:.1f}', 
                (weeks_pred[i], actual), 
                textcoords="offset points", 
                xytext=(0,10), 
                ha='center',
                fontsize=8)

plt.annotate(f'Future Pred: {next_week_prediction:.1f}', 
            (future_week, next_week_prediction), 
            textcoords="offset points", 
            xytext=(0,15), 
            ha='center',
            fontsize=9,
            weight='bold')

plt.tight_layout()
plt.show()

# Print summary
print(f"\nSummary:")
print(f"Model learned the pattern and predicts: {next_week_prediction:.1f} after {last_sequence}")
