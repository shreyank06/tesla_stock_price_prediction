import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Load the weekly Tesla stock data (assumes it's in the same directory)
weekly_data_path = 'tesla_stock_weekly.csv'
tesla_weekly = pd.read_csv(weekly_data_path, index_col='Date', parse_dates=True)

# Select the column to decompose (e.g., 'Price')
series = tesla_weekly['High']

# Decompose the time series data using seasonal decomposition
result = seasonal_decompose(series, model='multiplicative', period=52)  # period=52 for weekly data

# Plot the decomposition results
result.plot()
plt.suptitle('Seasonal Decomposition of Tesla Weekly Stock Price', fontsize=16)
plt.show()
