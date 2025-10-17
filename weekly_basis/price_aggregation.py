import pandas as pd

# Load the dataset from the current working directory
file_path = 'tesla_stock_price_history.csv'
tesla_data = pd.read_csv(file_path)

# Convert 'Date' column to datetime format
tesla_data['Date'] = pd.to_datetime(tesla_data['Date'], format='%m/%d/%Y')

# Set 'Date' as the index
tesla_data.set_index('Date', inplace=True)

# Clean up the 'Change %' column by removing the '%' sign and converting it to numeric
tesla_data['Change %'] = tesla_data['Change %'].replace({'%': ''}, regex=True).astype(float)

# Convert the 'Vol.' column to numeric by removing the 'M' and 'B' suffixes
tesla_data['Vol.'] = tesla_data['Vol.'].replace({'M': '*1e6', 'B': '*1e9'}, regex=True).map(pd.eval).astype(float)

# Resample data to weekly frequency, using the mean for numeric columns
tesla_weekly = tesla_data.resample('W').agg({
    'Price': 'mean',
    'Open': 'mean',
    'High': 'mean',
    'Low': 'mean',
    'Vol.': 'mean',
    'Change %': 'mean'  # You can choose 'mean' or 'last' for the percentage change
})

# Save the aggregated weekly data to a new CSV file
tesla_weekly.to_csv('tesla_stock_weekly.csv')

# Display the first few rows of the aggregated weekly data
tesla_weekly.head()
