from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# ARIMA model requires the target column to be the only column (no extra features)
df_arima = df[['Week_Ending', 'High']]
df_arima.set_index('Week_Ending', inplace=True)

# Split into train/test sets (80% train, 20% test)
train_size = int(len(df_arima) * 0.8)
train, test = df_arima[:train_size], df_arima[train_size:]

# Fit an ARIMA model (p=1, d=1, q=1 as an example)
arima_model = ARIMA(train, order=(1,1,1))
arima_fit = arima_model.fit()

# Forecast
forecast = arima_fit.forecast(steps=len(test))

# Evaluate the ARIMA model performance
rmse = np.sqrt(mean_squared_error(test, forecast))
print(f"ARIMA RMSE: {rmse:.2f}")

# Plot the forecast
plt.figure(figsize=(12, 6))
plt.plot(train.index, train['High'], label='Train')
plt.plot(test.index, test['High'], label='Test', color='orange')
plt.plot(test.index, forecast, label='Forecast', color='green')
plt.title('ARIMA Model: Actual vs Forecasted Prices')
plt.xlabel('Date')
plt.ylabel('High Price')
plt.legend()
plt.show()
