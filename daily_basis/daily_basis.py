import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('Tesla Stock Price History (2).csv')

# Convert Date column to datetime and set as index
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Sort by date to ensure chronological order
df = df.sort_index()

# Display basic info
print("Data Info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())
print("\nLast few rows:")
print(df.tail())

# Check for missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Use 'High' price as target variable
ts_high = df['High']

# Plot the time series
plt.figure(figsize=(12, 6))
plt.plot(ts_high)
plt.title('Tesla Stock High Price Time Series')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.grid(True)
plt.show()

# Check stationarity using Augmented Dickey-Fuller test
def check_stationarity(timeseries):
    result = adfuller(timeseries.dropna())
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'   {key}: {value}')
    
    if result[1] <= 0.05:
        print("Series is stationary")
        return True
    else:
        print("Series is not stationary")
        return False

print("\nStationarity Check for Original Series:")
is_stationary = check_stationarity(ts_high)

# If not stationary, difference the series
if not is_stationary:
    ts_high_diff = ts_high.diff().dropna()
    print("\nStationarity Check for Differenced Series:")
    check_stationarity(ts_high_diff)
    ts_for_model = ts_high_diff
else:
    ts_for_model = ts_high

# Split data into train and test (last 30 days for testing)
train_size = int(len(ts_high) * 0.9)
train = ts_high[:train_size]
test = ts_high[train_size:]

print(f"\nTraining data: {len(train)} points")
print(f"Testing data: {len(test)} points")

# Find optimal ARIMA parameters using AIC
def find_best_arima_params(ts, max_p=5, max_d=2, max_q=5):
    best_aic = np.inf
    best_order = None
    best_model = None
    
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(ts, order=(p, d, q))
                    fitted_model = model.fit()
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        best_model = fitted_model
                except:
                    continue
    
    return best_order, best_aic, best_model

print("\nFinding best ARIMA parameters...")
best_order, best_aic, best_model = find_best_arima_params(train)

print(f"Best ARIMA order: {best_order}")
print(f"Best AIC: {best_aic}")

# Fit the model with best parameters
model = ARIMA(train, order=best_order)
fitted_model = model.fit()

print("\nModel Summary:")
print(fitted_model.summary())

# Forecast on test set
forecast_steps = len(test)
forecast = fitted_model.get_forecast(steps=forecast_steps)
forecast_values = forecast.predicted_mean
confidence_intervals = forecast.conf_int()

# Calculate metrics
mse = mean_squared_error(test, forecast_values)
rmse = np.sqrt(mse)
mae = mean_absolute_error(test, forecast_values)

print(f"\nModel Performance on Test Set:")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# Plot actual vs predicted
plt.figure(figsize=(15, 8))
plt.plot(train.index, train, label='Training Data', color='blue')
plt.plot(test.index, test, label='Actual Test Data', color='green')
plt.plot(test.index, forecast_values, label='ARIMA Forecast', color='red')
plt.fill_between(test.index, 
                confidence_intervals.iloc[:, 0], 
                confidence_intervals.iloc[:, 1], 
                color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Tesla Stock High Price - ARIMA Model Forecast vs Actual')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.legend()
plt.grid(True)
plt.show()

# Forecast next 10 days
future_steps = 10
future_forecast = fitted_model.get_forecast(steps=future_steps)
future_values = future_forecast.predicted_mean
future_conf_int = future_forecast.conf_int()

# Create future dates
last_date = ts_high.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_steps)

print(f"\nNext {future_steps} Days Forecast:")
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted_High': future_values,
    'Lower_CI': future_conf_int.iloc[:, 0],
    'Upper_CI': future_conf_int.iloc[:, 1]
})
print(forecast_df.round(2))

# Plot full series with future forecast
plt.figure(figsize=(15, 8))
plt.plot(ts_high.index, ts_high, label='Historical Data', color='blue')
plt.plot(future_dates, future_values, label='Future Forecast', color='red', marker='o')
plt.fill_between(future_dates, 
                future_conf_int.iloc[:, 0], 
                future_conf_int.iloc[:, 1], 
                color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Tesla Stock High Price - Historical Data and 10-Day Forecast')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Additional: Residual analysis
residuals = fitted_model.resid

plt.figure(figsize=(15, 10))

# Residuals plot
plt.subplot(2, 2, 1)
plt.plot(residuals)
plt.title('Residuals over Time')
plt.xlabel('Time')
plt.ylabel('Residuals')
plt.grid(True)

# Residuals histogram
plt.subplot(2, 2, 2)
plt.hist(residuals, bins=50, alpha=0.7)
plt.title('Residuals Distribution')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.grid(True)

# Q-Q plot
plt.subplot(2, 2, 3)
from scipy import stats
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot of Residuals')

# ACF of residuals
plt.subplot(2, 2, 4)
from statsmodels.graphics.tsaplots import plot_acf
plot_acf(residuals, lags=40, alpha=0.05)
plt.title('ACF of Residuals')

plt.tight_layout()
plt.show()

# Print final forecast in a nice format
print("\n" + "="*60)
print("TESLA STOCK HIGH PRICE - 10-DAY FORECAST")
print("="*60)
for i, (date, price, lower, upper) in enumerate(zip(forecast_df['Date'], 
                                                   forecast_df['Forecasted_High'], 
                                                   forecast_df['Lower_CI'], 
                                                   forecast_df['Upper_CI']), 1):
    print(f"Day {i:2d} ({date.strftime('%Y-%m-%d')}): ${price:7.2f} "
          f"[${lower:6.2f} - ${upper:6.2f}]")