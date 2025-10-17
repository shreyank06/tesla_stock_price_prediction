import pandas as pd

# Load the dataset
df = pd.read_csv('tesla_updated_data.csv')

# Flip the dataset upside down
df_flipped = df.iloc[::-1].reset_index(drop=True)

# Save the flipped dataset to a new CSV file
df_flipped.to_csv('tesla_weekly_data_flipped.csv', index=False)

print("Dataset has been flipped and saved as 'tesla_weekly_data_flipped.csv'")
