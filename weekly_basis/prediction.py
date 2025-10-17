import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from datetime import timedelta

# Load the weekly Tesla stock data (assumes it's in the same directory)
weekly_data_path = 'tesla_stock_weekly.csv'
tesla_weekly = pd.read_csv(weekly_data_path, index_col='Date', parse_dates=True)

# Define the target variable (High price) and the input features (other columns)
X = tesla_weekly.drop(columns='High')  # All columns except 'High' are input features
y = tesla_weekly['High']  # Target variable

# Split data into training and test sets (80% train, 20% test)
train_size = int(len(y) * 0.8)
X_train, X_test, y_train, y_test = X[:train_size], X[train_size:], y[:train_size], y[train_size:]

# Scale the features and target variable
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

# Reshape the input to be 3D for LSTM [samples, time steps, features]
X_train_scaled = np.reshape(X_train_scaled, (X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_scaled = np.reshape(X_test_scaled, (X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# Build the LSTM model
model = Sequential()
model.add(LSTM(units=64, activation='relu', input_shape=(X_train_scaled.shape[1], X_train_scaled.shape[2])))
model.add(Dense(units=1))  # Output layer with a single neuron for regression

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

# Define Early Stopping callback
early_stopping = EarlyStopping(
    monitor='val_loss',    # Monitor validation loss
    patience=30,           # Number of epochs with no improvement after which training will be stopped
    restore_best_weights=True,  # Restore model weights from the epoch with the best value of the monitored quantity
    verbose=1,             # Print messages when stopping
    min_delta=0.001,       # Minimum change to qualify as an improvement
    mode='min'             # Training will stop when the quantity monitored has stopped decreasing
)

# Train the model with early stopping
history = model.fit(
    X_train_scaled, 
    y_train_scaled, 
    epochs=200,            # Increased maximum epochs since we have early stopping
    batch_size=32, 
    validation_data=(X_test_scaled, y_test_scaled), 
    verbose=1,
    callbacks=[early_stopping]  # Add early stopping callback
)

# Print the number of epochs actually trained
print(f"Training stopped after {len(history.history['loss'])} epochs")

# Plot the training and validation loss
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss with Early Stopping')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Predict the test data
y_pred_scaled = model.predict(X_test_scaled)

# Inverse transform the predictions and actual values to get them back to the original scale
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_actual = scaler_y.inverse_transform(y_test_scaled)

# Calculate Mean Absolute Error (MAE) for the test data prediction
mae_test = mean_absolute_error(y_test_actual, y_pred)
print(f"Mean Absolute Error (MAE) for test data: {mae_test}")

# Plot actual vs predicted values for test data
plt.figure(figsize=(10, 6))
plt.plot(y_test_actual, label='Actual High (Test Data)', color='blue')
plt.plot(y_pred, label='Predicted High (Test Data)', linestyle='--', color='orange')
plt.title('Actual vs Predicted Tesla Stock High Prices (Test Data)')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.legend()
plt.grid(True)
plt.show()

# Predict the next 5 weeks using the trained LSTM model
forecast_steps = 5
forecast = []

# Start with the last known data point
current_input = X_test_scaled[-1].reshape(1, 1, X_test_scaled.shape[2])

for _ in range(forecast_steps):
    # Predict the next value
    forecast_value_scaled = model.predict(current_input, verbose=0)
    forecast_value = scaler_y.inverse_transform(forecast_value_scaled)
    forecast.append(forecast_value[0, 0])
    
    # Use the last available data for each forecast step (simplified approach)
    current_input = X_test_scaled[-1].reshape(1, 1, X_test_scaled.shape[2])

# Create the date range for the forecasted dates
forecast_dates = pd.date_range(start=tesla_weekly.index[-1] + timedelta(weeks=1), periods=forecast_steps, freq='W')

# Create a DataFrame for the forecasted values
forecast_df = pd.DataFrame({
    'Date': forecast_dates,
    'Forecasted High': forecast
})

# Plot the actual, predicted (test data), and forecasted values
plt.figure(figsize=(12, 8))
plt.plot(tesla_weekly.index, y, label='Actual High (All Data)', color='blue', alpha=0.7)
plt.plot(y_test.index, y_pred, label='Predicted High (Test Data)', linestyle='--', color='orange')
plt.plot(forecast_dates, forecast, label='Forecasted High (Next 5 Weeks)', marker='o', color='green')
plt.title('Actual, Predicted (Test Data), and Forecasted Tesla Stock High Prices')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Save the test data predictions and the 5-week forecast to a CSV file
test_predictions_df = pd.DataFrame({
    'Date': y_test.index,
    'Actual High': y_test_actual.flatten(),
    'Predicted High': y_pred.flatten()
})

# Add the 5-week forecast to the DataFrame
forecast_df = forecast_df.rename(columns={'Forecasted High': 'Predicted High'})
forecast_df['Actual High'] = None  # No actual value for the forecasted dates

# Combine test predictions and forecast
combined_df = pd.concat([test_predictions_df, forecast_df], ignore_index=True)

# Save the predictions to a CSV file
combined_df.to_csv('tesla_stock_predictions_test_and_forecast_lstm.csv', index=False)

# Print the saved predictions for test data and forecast
print(combined_df)

# Print training summary
print(f"\nTraining Summary:")
print(f"Final Training Loss: {history.history['loss'][-1]:.6f}")
print(f"Final Validation Loss: {history.history['val_loss'][-1]:.6f}")
print(f"Best Validation Loss: {min(history.history['val_loss']):.6f}")
print(f"Early Stopping triggered at epoch: {len(history.history['loss'])}")