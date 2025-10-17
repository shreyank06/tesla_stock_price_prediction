import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')
import sys
import matplotlib
matplotlib.use('Agg')

# Load the data
df = pd.read_csv('tesla_weekly_data_flipped.csv')

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Sort by date to ensure chronological order
df = df.sort_values('Date').reset_index(drop=True)

print("Data shape:", df.shape)
print("\nFirst and last rows:")
print(df.tail())

# Data preprocessing
def prepare_data(df, lookback=10):
    # Use Low price for prediction
    Low_prices = df['Low'].values.reshape(-1, 1)
    dates = df['Date'].values  # Keep track of the dates
    
    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(Low_prices)
    
    # Create sequences for X (features) and y (target) and their corresponding dates
    X, y, date_sequences = [], [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i, 0])  # Lookback data (10 previous weeks)
        y.append(scaled_data[i, 0])  # Next week's Low price
        date_sequences.append(dates[i])  # Corresponding date for the sequence
    
    return np.array(X), np.array(y), scaler, date_sequences

# Prepare the data
lookback = 2  # Use 10 weeks of data to predict the next week
X, y, scaler, date_sequences = prepare_data(df, lookback)

# Reshape X for Linear Regression (samples, features)
X = X.reshape(X.shape[0], X.shape[1])  # We don't need 3D for Linear Regression

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Split data into train and test (80-20 split)
split_ratio = 0.8
split_index = int(len(X) * split_ratio)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Get the test data dates
test_dates = date_sequences[split_index:]

# Offset test dates by 10 weeks (shift future prediction dates)
test_dates_10_weeks_ago = [pd.to_datetime(date) - pd.Timedelta(weeks=10) for date in test_dates]

print(f"Test dates (original): {test_dates[:5]}")  # Show first 5
print(f"Test dates (10 weeks ago): {test_dates_10_weeks_ago[:5]}")  # Show first 5 after offset

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Build Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

# Inverse transform the predictions
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_actual = scaler.inverse_transform(y_pred.reshape(-1, 1))

# Calculate metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print(f"\nModel Performance:")
print(f"Mean Absolute Error: ${mae:.2f}")
print(f"Root Mean Squared Error: ${rmse:.2f}")

# Function to predict future prices (for 3 weeks)
def predict_future(model, last_sequence, scaler, steps=3):
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(steps):
        # Predict next value using Linear Regression
        next_pred = model.predict(current_sequence.reshape(1, -1))
        predictions.append(next_pred[0])
        
        # Update sequence for next prediction
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[-1] = next_pred[0]
    
    # Convert predictions back to original scale
    predictions = np.array(predictions).reshape(-1, 1)
    predictions_actual = scaler.inverse_transform(predictions)
    
    return predictions_actual.flatten()

# Get the last sequence from the data
last_sequence = X[-1]

# Predict next 3 weeks (instead of 6)
future_predictions = predict_future(model, last_sequence, scaler, steps=3)

print(f"\nNext 3 weeks Low price predictions:")
for i, pred in enumerate(future_predictions, 1):
    print(f"Week {i}: ${pred:.2f}")

# Create future dates (shifted by 10 weeks from the last date of historical data)
last_date = df['Date'].iloc[-1]
future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, 4)]  # Only 3 weeks ahead

# Create prediction dataframe with weeks and dates
future_predictions_df = pd.DataFrame({
    'Week_Number': [f'Week {i}' for i in range(1, 4)],
    'Prediction_Date': future_dates,
    'Predicted_Low_Price': future_predictions,
    'Prediction_Made_On': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'Model_Type': 'Linear Regression',
    'Lookback_Weeks': lookback,
    'Model_MAE': mae,
    'Model_RMSE': rmse,
})

print("\nFuture Predictions DataFrame:")
print(future_predictions_df)

# Save predictions to a new CSV file
predictions_filename = 'tesla_Low_price_predictions_linear_regression.csv'
future_predictions_df.to_csv(predictions_filename, index=False)
print(f"\nPredictions saved to '{predictions_filename}'")

# Plotting
plt.figure(figsize=(15, 10))

# Plot 1: Actual vs Predicted on test data
plt.subplot(2, 2, 1)
plt.plot(y_test_actual, label='Actual Low Price', color='blue')
plt.plot(y_pred_actual, label='Predicted Low Price', color='red')
plt.title('Test Data: Actual vs Predicted')
plt.xlabel('Week')
plt.ylabel('Low Price ($)')
plt.legend()

# Plot 2: Full timeline with predictions
plt.subplot(2, 1, 2)
full_timeline = df['Date'].iloc[lookback:]
test_timeline = full_timeline[split_index:]

plt.plot(df['Date'], df['Low'], label='Historical Low Price', color='blue', alpha=0.7)
plt.plot(test_timeline, y_test_actual, label='Test Actual', color='green', alpha=0.7)
plt.plot(test_timeline, y_pred_actual, label='Test Predicted', color='red', alpha=0.7)

# Add future predictions
plt.scatter(future_dates, future_predictions, color='red', s=100, zorder=5, 
           label='Future Predictions', edgecolors='black')

# Annotate predictions
for i, (date, pred) in enumerate(zip(future_dates, future_predictions)):
    plt.annotate(f'Week {i+1}\n${pred:.2f}', (date, pred), 
                textcoords="offset points", xytext=(0,15), ha='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

plt.title('Tesla Weekly Low Price Prediction (Linear Regression Model)')
plt.xlabel('Date')
plt.ylabel('Low Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('tesla_low_price_predictions_linear_regression_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Save combined predictions to CSV with errors
absolute_errors = np.abs(y_pred_actual.flatten() - y_test_actual.flatten())
percentage_errors = (absolute_errors / y_test_actual.flatten()) * 100

test_predictions_df = pd.DataFrame({
    'Prediction Date': df['Date'].iloc[split_index + lookback:split_index + lookback + len(y_test_actual)],
    'Actual Price': y_test_actual.flatten(),
    'Predicted Price': y_pred_actual.flatten(),
    'Absolute Error': absolute_errors,
    'Percentage Error': percentage_errors
})

# Add future predictions to the DataFrame
future_predictions_df = pd.DataFrame({
    'Prediction Date': future_dates,
    'Actual Price': [None] * len(future_dates),
    'Predicted Price': future_predictions,
    'Absolute Error': [None] * len(future_dates),
    'Percentage Error': [None] * len(future_dates)
})

# Concatenate test predictions and future predictions
combined_predictions_df = pd.concat([test_predictions_df, future_predictions_df], ignore_index=False)

# Save combined predictions to CSV file
combined_predictions_filename = 'tesla_low_combined_predictions_linear_regression.csv'
combined_predictions_df.to_csv(combined_predictions_filename, index=False)
print(f"\nCombined predictions with errors saved to '{combined_predictions_filename}'")

# After creating test_predictions_df, add:
print("\n=== TEST DATA DATE RANGE ===")
print(f"Test predictions start: {test_predictions_df['Prediction Date'].iloc[0]}")
print(f"Test predictions end: {test_predictions_df['Prediction Date'].iloc[-1]}")
print(f"Historical data ends: {df['Date'].iloc[-1]}")