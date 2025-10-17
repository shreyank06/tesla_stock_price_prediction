import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from datetime import timedelta
import joblib  # For saving and loading models

# Load the weekly Tesla stock data (assumes it's in the same directory)
weekly_data_path = 'tesla_stock_weekly.csv'
tesla_weekly = pd.read_csv(weekly_data_path, index_col='Date', parse_dates=True)

# Define the input variables (features) and the target variable (Low)
X = tesla_weekly[['Price', 'Open', 'High', 'Vol.', 'Change %']]
y = tesla_weekly['Low']  # Target variable is 'Low' now

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Check if pre-trained models exist
try:
    low_model = joblib.load('low_model.pkl')
    error_model = joblib.load('error_model.pkl')
    print("Loaded pre-trained models.")
except FileNotFoundError:
    # If no pre-trained model exists, train new models
    print("No pre-trained models found. Training new models...")
    
    # Initialize and train the Random Forest model for Low price prediction
    low_model = RandomForestRegressor(n_estimators=100, random_state=42)
    low_model.fit(X_train, y_train)
    
    # Train a second model to predict the error (difference between actual and predicted)
    y_pred = low_model.predict(X_test)
    y_error = y_test - y_pred
    error_model = RandomForestRegressor(n_estimators=100, random_state=42)
    error_model.fit(X_test, y_error)
    
    # Save the trained models for future use
    joblib.dump(low_model, 'low_model.pkl')
    joblib.dump(error_model, 'error_model.pkl')
    print("New models trained and saved.")

# Predict the Low prices for the test set
y_pred = low_model.predict(X_test)

# Calculate the error (difference between actual and predicted Low prices)
y_error = y_test - y_pred

# Predict the errors for the test set
y_error_pred = error_model.predict(X_test)

# Combine both predictions:
# - Predict Low using low_model
# - Predict error using error_model
combined_pred = y_pred + y_error_pred

# Evaluate the performance of both models
mae_low = mean_absolute_error(y_test, y_pred)
mae_error = mean_absolute_error(y_error, y_error_pred)
print(f"Mean Absolute Error (MAE) for Low Prediction: {mae_low}")
print(f"Mean Absolute Error (MAE) for Error Prediction: {mae_error}")

# Forecast the next week's Low price and error (using the most recent data)
latest_data = tesla_weekly[['Price', 'Open', 'High', 'Vol.', 'Change %']].iloc[-1:]
next_week_low = low_model.predict(latest_data)[0]
next_week_error = error_model.predict(latest_data)[0]
next_week_combined = next_week_low + next_week_error

# Show the forecasted Low price and predicted error for next week
next_week_date = tesla_weekly.index[-1] + timedelta(weeks=1)
print(f"Predicted Tesla stock Low for next week ({next_week_date}): {next_week_low}")
print(f"Predicted error for next week: {next_week_error}")
print(f"Total predicted Low for next week (with error): {next_week_combined}")

# Prepare the predictions for the test set to store in CSV
predictions_df = pd.DataFrame({
    'Date': y_test.index,
    'Actual Low': y_test,
    'Predicted Low': y_pred,
    'Actual Error': y_error,  # Actual error added here
    'Predicted Error': y_error_pred,
    'Total Predicted Low (with error)': combined_pred
})

# Add the prediction for the next week to the DataFrame
next_week_pred_df = pd.DataFrame({
    'Date': [next_week_date],
    'Actual Low': [None],  # No actual value for next week
    'Predicted Low': [next_week_low],
    'Actual Error': [None],  # No actual error for next week
    'Predicted Error': [next_week_error],
    'Total Predicted Low (with error)': [next_week_combined]
})

# Concatenate the test set predictions with the next week's prediction
predictions_df = pd.concat([predictions_df, next_week_pred_df], ignore_index=True)

# Save the predictions to a CSV file
predictions_df.to_csv('tesla_stock_low_predictions_with_error_and_total.csv', index=False)

# Plot the actual vs predicted Low values for the test set, including error
plt.plot(y_test.index, y_test, label='Actual Low')
plt.plot(y_test.index, y_pred, label='Predicted Low', linestyle='--')
plt.plot(y_test.index, combined_pred, label='Total Predicted Low (with error)', linestyle=':')
plt.title('Actual vs Predicted Tesla Stock Low Prices (with Error)')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()
