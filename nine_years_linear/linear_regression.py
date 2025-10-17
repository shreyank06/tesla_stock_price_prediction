import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load the dataset
data = pd.read_csv('tesla_weekly_data_flipped.csv')

# Data Preprocessing
data = data[['Date', 'Price', 'Open', 'High', 'Low', 'Vol.', 'Change %']]  # Select relevant columns

# Handle volume (Vol.) column (remove 'M', 'B' and convert to float)
def convert_volume(vol):
    if 'M' in vol:
        return float(vol.replace('M', '')) * 1e6  # Convert millions to actual value
    elif 'B' in vol:
        return float(vol.replace('B', '')) * 1e9  # Convert billions to actual value
    else:
        return float(vol)  # If it's already a number without 'M' or 'B'

# Apply the conversion function to the 'Vol.' column
data['Vol.'] = data['Vol.'].apply(convert_volume)

# Convert 'Change %' from string percentage to float decimal
data['Change %'] = data['Change %'].str.replace('%', '').astype(float) / 100

# Shift the 'High' column by 3 weeks to predict 3 weeks ahead
data['High_3_weeks_ahead'] = data['High'].shift(-3)

# Drop the last 3 rows, as they have no valid target for prediction
data = data.dropna()

# Features (X) and target (y)
features = ['Price', 'Open', 'High', 'Low', 'Vol.', 'Change %']
target = 'High_3_weeks_ahead'

X = data[features]
y = data[target]

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Initialize and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's performance
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Combine actual and predicted values into a new DataFrame
predictions_df = pd.DataFrame({
    'Date': data.loc[y_test.index, 'Date'],  # Use the Date from the original DataFrame
    'Actual High': y_test,
    'Predicted High (3 Weeks Ahead)': y_pred
})

# Save the predictions to a CSV file
predictions_df.to_csv('tesla_high_price_predictions.csv', index=False)

print(predictions_df.head())  # To show some of the predictions in the terminal
