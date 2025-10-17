import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
if tf.executing_eagerly() is False:
    tf.compat.v1.enable_eager_execution()


# Load the data
df = pd.read_csv('tesla_weekly_data_flipped.csv')

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Sort by date to ensure chronological order
df = df.sort_values('Date').reset_index(drop=True)

print("Data shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Data preprocessing
def prepare_data(df, lookback=10):
    # Use High price for prediction
    high_prices = df['High'].values.reshape(-1, 1)
    
    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(high_prices)
    
    # Create sequences for LSTM
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i, 0])
        y.append(scaled_data[i, 0])
    
    return np.array(X), np.array(y), scaler, scaled_data

# Prepare the data
lookback = 10  # Use 10 weeks of data to predict the next week
X, y, scaler, scaled_data = prepare_data(df, lookback)

# Reshape X for LSTM (samples, time steps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Split data into train and test (80-20 split)
split_ratio = 0.8
split_index = int(len(X) * split_ratio)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Build LSTM model
def build_lstm_model(lookback):
    model = Sequential()
    
    # First LSTM layer
    model.add(LSTM(units=50, return_sequences=True, input_shape=(lookback, 1)))
    model.add(Dropout(0.2))
    
    # Second LSTM layer
    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(0.2))
    
    # Third LSTM layer
    model.add(LSTM(units=50))
    model.add(Dropout(0.2))
    
    # Output layer
    model.add(Dense(units=1))
    
    # Compile the model
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    
    return model

# Check if pre-existing model exists
model_path = 'tesla_high_price_lstm_model.h5'
model_exists = os.path.exists(model_path)

if model_exists:
    print(f"\nPre-existing model found at '{model_path}'. Loading model...")
    model = load_model(model_path)
    print("Model loaded successfully!")
    
    # Ask user if they want to continue training or just use existing model
    print("\nOptions:")
    print("1. Use existing model without additional training")
    print("2. Continue training the existing model")
    
    try:
        choice = int(input("Enter your choice (1 or 2): "))
    except:
        choice = 1  # Default to using existing model
    
    if choice == 2:
        print("\nContinuing training with existing model...")
        # You can adjust these parameters for continued training
        additional_epochs = int(input("Enter number of additional epochs to train (default: 100): ") or "100")
        
        history_continued = model.fit(
            X_train, y_train,
            epochs=additional_epochs,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=1,
            shuffle=False,
            initial_epoch=model.history.epoch[-1] + 1 if hasattr(model, 'history') and model.history.epoch else 0
        )
        
        # Combine histories if available
        if hasattr(model, 'history') and hasattr(history_continued, 'history'):
            # This is a simplified approach - in practice, you might want to save and load training history separately
            print("Training continued successfully!")
        
        # Save the updated model
        model.save(model_path)
        print(f"Updated model saved to '{model_path}'")
    else:
        print("Using existing model without additional training.")
        history = None  # No history available for pre-trained model
        
else:
    print("\nNo pre-existing model found. Creating and training a new model...")
    model = build_lstm_model(lookback)
    
    print("Model architecture:")
    model.summary()
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=300,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1,
        shuffle=False
    )
    
    # Save the model
    model.save(model_path)
    print(f"New model saved as '{model_path}'")

# Make predictions on test data
y_pred = model.predict(X_test)

# Inverse transform the predictions
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_actual = scaler.inverse_transform(y_pred)

# Calculate metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print(f"\nModel Performance:")
print(f"Mean Absolute Error: ${mae:.2f}")
print(f"Root Mean Squared Error: ${rmse:.2f}")

# Function to predict future prices
def predict_future(model, last_sequence, scaler, steps=3):
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(steps):
        # Predict next value
        next_pred = model.predict(current_sequence.reshape(1, lookback, 1), verbose=0)
        predictions.append(next_pred[0, 0])
        
        # Update sequence for next prediction
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[-1] = next_pred[0, 0]
    
    # Convert predictions back to original scale
    predictions = np.array(predictions).reshape(-1, 1)
    predictions_actual = scaler.inverse_transform(predictions)
    
    return predictions_actual.flatten()

# Get the last sequence from the data
last_sequence = scaled_data[-lookback:].flatten()

# Predict next 3 weeks
future_predictions = predict_future(model, last_sequence, scaler, steps=3)

print(f"\nNext 3 weeks High price predictions:")
for i, pred in enumerate(future_predictions, 1):
    print(f"Week {i}: ${pred:.2f}")

# Create future dates
last_date = df['Date'].iloc[-1]
future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, 4)]

# Create prediction dataframe with weeks and dates
future_predictions_df = pd.DataFrame({
    'Week_Number': [f'Week {i}' for i in range(1, 4)],
    'Prediction_Date': future_dates,
    'Predicted_High_Price': future_predictions,
    'Prediction_Made_On': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'Model_Type': 'LSTM',
    'Lookback_Weeks': lookback,
    'Model_MAE': mae,
    'Model_RMSE': rmse,
    'Model_Source': 'Pre-existing' if model_exists and 'choice' in locals() and choice == 1 else 'Newly trained/retrained'
})

print("\nFuture Predictions DataFrame:")
print(future_predictions_df)

# Save predictions to a new CSV file
predictions_filename = 'tesla_high_price_predictions.csv'
future_predictions_df.to_csv(predictions_filename, index=False)
print(f"\nPredictions saved to '{predictions_filename}'")

# Plotting
plt.figure(figsize=(15, 10))

# Plot 1: Training history (only if we have history data)
if not model_exists or ('choice' in locals() and choice == 2):
    plt.subplot(2, 2, 1)
    if model_exists and choice == 2:
        # Use continued training history
        training_history = history_continued.history
        plt.plot(training_history['loss'], label='Training Loss')
        plt.plot(training_history['val_loss'], label='Validation Loss')
        plt.title('Continued Training Loss')
    else:
        # Use new training history
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
else:
    # No training history available for pre-existing model used without retraining
    plt.subplot(2, 2, 1)
    plt.text(0.5, 0.5, 'Using pre-existing model\nNo training history available', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
    plt.title('Model Info')
    plt.axis('off')

# Plot 2: Actual vs Predicted on test data
plt.subplot(2, 2, 2)
plt.plot(y_test_actual, label='Actual High Price', color='blue')
plt.plot(y_pred_actual, label='Predicted High Price', color='red')
plt.title('Test Data: Actual vs Predicted')
plt.xlabel('Week')
plt.ylabel('High Price ($)')
plt.legend()

# Plot 3: Full timeline with predictions
plt.subplot(2, 1, 2)
full_timeline = df['Date'].iloc[lookback:]
test_timeline = full_timeline[split_index:]

plt.plot(df['Date'], df['High'], label='Historical High Price', color='blue', alpha=0.7)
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

model_source = 'Pre-existing' if model_exists and 'choice' in locals() and choice == 1 else 'Newly trained/retrained'
plt.title(f'Tesla Weekly High Price Prediction ({model_source} Model)')
plt.xlabel('Date')
plt.ylabel('High Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('tesla_price_predictions_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("PREDICTION SUMMARY")
print("="*50)
print(f"Model used: {future_predictions_df['Model_Source'].iloc[0]}")
print(f"Next 3 weeks predictions for Tesla high price:")
print(f"Last historical date: {last_date.strftime('%Y-%m-%d')}")
print(f"Last historical high price: ${df['High'].iloc[-1]:.2f}")
print("\nFuture predictions:")
print(future_predictions_df[['Week_Number', 'Prediction_Date', 'Predicted_High_Price']].to_string(index=False))

# Check lengths of actual and predicted values
print(f"Length of y_test_actual: {len(y_test_actual)}")
print(f"Length of y_pred_actual: {len(y_pred_actual)}")

# Ensure both arrays have the same length before proceeding
if len(y_test_actual) != len(y_pred_actual):
    print(f"Error: Length mismatch between actual and predicted values.")
else:
    # Calculate errors only if the lengths match
    absolute_errors = np.abs(y_pred_actual.flatten() - y_test_actual.flatten())
    percentage_errors = (absolute_errors / y_test_actual.flatten()) * 100

    # Add absolute and percentage errors to the test predictions DataFrame
    test_predictions_df = pd.DataFrame({
        'Prediction Date': df['Date'].iloc[split_index:split_index+len(y_test_actual)],  # Match dates to the actual test data length
        'Actual Price': y_test_actual.flatten(),
        'Predicted Price': y_pred_actual.flatten(),
        'Absolute Error': absolute_errors,
        'Percentage Error': percentage_errors
    })

    # Add future predictions to the DataFrame (without actual prices, so errors will be NaN)
    future_predictions_df = pd.DataFrame({
        'Prediction Date': future_dates,
        'Actual Price': [None] * len(future_dates),  # No actual values for future dates
        'Predicted Price': future_predictions,
        'Absolute Error': [None] * len(future_dates),  # No errors for future predictions
        'Percentage Error': [None] * len(future_dates)  # No errors for future predictions
    })

    # Concatenate the test predictions and future predictions
    combined_predictions_df = pd.concat([test_predictions_df, future_predictions_df], ignore_index=True)

    # Save the combined predictions with errors to a CSV file
    combined_predictions_filename = 'tesla_combined_predictions_with_errors.csv'
    combined_predictions_df.to_csv(combined_predictions_filename, index=False)

    print(f"\nCombined predictions with errors saved to '{combined_predictions_filename}'")
