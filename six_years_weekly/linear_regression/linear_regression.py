import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('tesla_weekly_data.csv')

# Convert Week_Ending to datetime and sort
df['Week_Ending'] = pd.to_datetime(df['Week_Ending'])
df = df.sort_values('Week_Ending').reset_index(drop=True)

# Create the target variable: High price for next 3 weeks
df['Next_3W_High'] = df['High'].shift(-3)

# Create features
def create_features(df):
    # Convert volume to numeric
    df['Volume'] = df['Vol.'].str.replace('M', '').astype(float)
    
    # Price-based features
    df['Price_Change'] = df['Price'].pct_change()
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Price_Volume'] = df['Price'] * df['Volume']
    
    # Moving averages
    df['MA_5'] = df['Price'].rolling(window=5).mean()
    df['MA_10'] = df['Price'].rolling(window=10).mean()
    df['MA_20'] = df['Price'].rolling(window=20).mean()
    
    # Price relative to moving averages
    df['Price_vs_MA5'] = df['Price'] / df['MA_5']
    df['Price_vs_MA10'] = df['Price'] / df['MA_10']
    
    # Volatility
    df['Volatility_5'] = df['Price'].rolling(window=5).std()
    df['Volatility_10'] = df['Price'].rolling(window=10).std()
    
    # Momentum indicators
    df['Momentum_5'] = df['Price'] - df['Price'].shift(5)
    df['Momentum_10'] = df['Price'] - df['Price'].shift(10)
    df['ROC_5'] = ((df['Price'] - df['Price'].shift(5)) / df['Price'].shift(5)) * 100
    df['ROC_10'] = ((df['Price'] - df['Price'].shift(10)) / df['Price'].shift(10)) * 100
    
    # Volume features
    df['Volume_MA_5'] = df['Volume'].rolling(window=5).mean()
    df['Volume_MA_10'] = df['Volume'].rolling(window=10).mean()
    df['Volume_Change'] = df['Volume'].pct_change()
    
    # Lag features (past values)
    for lag in [1, 2, 3, 4]:
        df[f'Price_Lag_{lag}'] = df['Price'].shift(lag)
        df[f'High_Lag_{lag}'] = df['High'].shift(lag)
        df[f'Low_Lag_{lag}'] = df['Low'].shift(lag)
        df[f'Open_Lag_{lag}'] = df['Open'].shift(lag)
        df[f'Volume_Lag_{lag}'] = df['Volume'].shift(lag)
        df[f'Change_Lag_{lag}'] = df['Change %'].str.replace('%', '').astype(float).shift(lag)
    
    # Price range and position
    df['Price_Range'] = df['High'] - df['Low']
    df['Price_Position'] = (df['Price'] - df['Low']) / (df['High'] - df['Low'])
    
    # Weekly change features
    df['Weekly_Change'] = df['Change %'].str.replace('%', '').astype(float)
    df['Weekly_Change_MA'] = df['Weekly_Change'].rolling(window=5).mean()
    
    return df

# Apply feature engineering
df = create_features(df)

# Prepare data for modeling
# Remove rows with NaN values (from rolling windows and shifts)
df_clean = df.dropna().reset_index(drop=True)

# Remove the last 3 rows since we don't have target values for them
df_clean = df_clean[:-3]

# Define features (X) and target (y)
feature_columns = [col for col in df_clean.columns if col not in 
                  ['Week_Ending', 'Next_3W_High', 'Vol.', 'Change %']]

X = df_clean[feature_columns]
y = df_clean['Next_3W_High']

print(f"Number of features: {len(feature_columns)}")
print(f"Features used: {feature_columns}")
print(f"Dataset shape: {X.shape}")

# Split data into train and test sets (chronological split)
split_point = int(len(X) * 0.8)
X_train, X_test = X[:split_point], X[split_point:]
y_train, y_test = y[:split_point], y[split_point:]

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Linear Regression': LinearRegression()
}

# Train and evaluate models
results = {}
predictions = {}

for name, model in models.items():
    if name == 'Linear Regression':
        # Use scaled features for linear regression
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        # Use original features for tree-based models
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    predictions[name] = y_pred
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }
    
    print(f"\n{name} Results:")
    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R² Score: {r2:.4f}")

# Feature importance for Random Forest
rf_model = models['Random Forest']
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Plot actual vs predicted values
plt.figure(figsize=(15, 10))

# Plot 1: Actual vs Predicted for best model
best_model_name = min(results, key=lambda x: results[x]['RMSE'])
plt.subplot(2, 2, 1)
plt.plot(y_test.values, label='Actual', marker='o')
plt.plot(predictions[best_model_name], label=f'Predicted ({best_model_name})', marker='x')
plt.title(f'Actual vs Predicted High Prices\n({best_model_name})')
plt.xlabel('Week Index')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True)

# Plot 2: Feature importance
plt.subplot(2, 2, 2)
top_features = feature_importance.head(10)
plt.barh(top_features['feature'], top_features['importance'])
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.gca().invert_yaxis()

# Plot 3: Model comparison
plt.subplot(2, 2, 3)
model_names = list(results.keys())
rmse_values = [results[name]['RMSE'] for name in model_names]
plt.bar(model_names, rmse_values)
plt.title('Model Comparison (RMSE)')
plt.ylabel('RMSE ($)')
plt.xticks(rotation=45)

# Plot 4: Prediction error
plt.subplot(2, 2, 4)
errors = y_test.values - predictions[best_model_name]
plt.scatter(predictions[best_model_name], errors, alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Prediction Errors')
plt.xlabel('Predicted Price')
plt.ylabel('Error (Actual - Predicted)')
plt.grid(True)

plt.tight_layout()
plt.show()

# Make predictions for the next 3 weeks
def predict_next_3_weeks(model, scaler, latest_data, feature_columns):
    """Predict the next 3 weeks' high prices"""
    
    # Prepare the latest data point for prediction
    latest_features = latest_data[feature_columns].values.reshape(1, -1)
    
    # Scale if using Linear Regression
    if hasattr(model, 'coef_'):  # Linear model
        latest_features_scaled = scaler.transform(latest_features)
        prediction = model.predict(latest_features_scaled)[0]
    else:
        prediction = model.predict(latest_features)[0]
    
    return prediction

# Get the latest data point
latest_data = df_clean.iloc[-1:]

print("\n" + "="*50)
print("PREDICTIONS FOR NEXT 3 WEEKS")
print("="*50)

# Use the best model for prediction
best_model = models[best_model_name]
next_high = predict_next_3_weeks(best_model, scaler, latest_data, feature_columns)

print(f"Current Week Ending: {latest_data['Week_Ending'].iloc[0].strftime('%Y-%m-%d')}")
print(f"Current High: ${latest_data['High'].iloc[0]:.2f}")
print(f"Predicted High for 3 Weeks from now: ${next_high:.2f}")
print(f"Predicted Change: {((next_high - latest_data['High'].iloc[0]) / latest_data['High'].iloc[0] * 100):.2f}%")

# Additional analysis
current_price = latest_data['Price'].iloc[0]
print(f"\nCurrent Price: ${current_price:.2f}")
print(f"Predicted High/Current Price Ratio: {(next_high / current_price):.2f}")

# Confidence interval (using Random Forest)
if hasattr(best_model, 'estimators_'):
    predictions_list = []
    for estimator in best_model.estimators_:
        pred = estimator.predict(latest_data[feature_columns])[0]
        predictions_list.append(pred)
    
    confidence_interval = np.percentile(predictions_list, [25, 75])
    print(f"75% Confidence Interval: ${confidence_interval[0]:.2f} - ${confidence_interval[1]:.2f}")