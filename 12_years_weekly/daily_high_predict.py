import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
import warnings
import datetime

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class TeslaDailyPricePredictor:
    """
    Predicts Tesla's daily high prices using Linear Regression.
    Outputs test results and 6-day forecast (starting from next Monday).
    """

    def __init__(self, data_path='tesla_daily_data.csv', lookback=30):
        self.data_path = data_path
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0.1, 0.9))
        self.model = LinearRegression()
        self.df = None

    def load_and_prepare_data(self):
        """Load and clean daily Tesla stock data (handles header or no-header CSV)"""
        df_preview = pd.read_csv(self.data_path, nrows=1)

        if 'Date' in df_preview.columns:
            self.df = pd.read_csv(self.data_path)
        else:
            self.df = pd.read_csv(self.data_path, header=None)
            self.df.columns = ['Date', 'Open', 'Close', 'High', 'Low', 'Volume', 'Change%']

        # Parse and clean dates
        self.df['Date'] = pd.to_datetime(self.df['Date'], errors='coerce', infer_datetime_format=True)
        self.df = self.df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

        print("=== DATA OVERVIEW ===")
        print(f"Data shape: {self.df.shape}")
        print(f"Date range: {self.df['Date'].min().strftime('%Y-%m-%d')} to {self.df['Date'].max().strftime('%Y-%m-%d')}")
        print(self.df.head())

        return self.df

    def prepare_sequences(self):
        """Create lookback sequences for supervised learning"""
        high_prices = self.df['High'].values.reshape(-1, 1)
        dates = self.df['Date'].values
        scaled_data = self.scaler.fit_transform(high_prices)

        X, y, date_sequences = [], [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i - self.lookback:i, 0])
            y.append(scaled_data[i, 0])
            date_sequences.append(dates[i])

        return np.array(X), np.array(y), date_sequences

    def split_data(self, X, y, date_sequences, split_ratio=0.8):
        """Split into training and testing sets"""
        split_index = int(len(X) * split_ratio)
        self.X_train, self.X_test = X[:split_index], X[split_index:]
        self.y_train, self.y_test = y[:split_index], y[split_index:]
        self.test_dates = pd.to_datetime(date_sequences[split_index:])
        return self.test_dates

    def train_model(self):
        self.model.fit(self.X_train, self.y_train)
        print("✓ Model training completed")

    def evaluate_model(self):
        """Evaluate model on test set"""
        y_pred = self.model.predict(self.X_test)
        y_test_actual = self.scaler.inverse_transform(self.y_test.reshape(-1, 1))
        y_pred_actual = self.scaler.inverse_transform(y_pred.reshape(-1, 1))

        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

        print(f"\n=== MODEL PERFORMANCE ===")
        print(f"MAE: ${mae:.2f}")
        print(f"RMSE: ${rmse:.2f}")

        return y_test_actual, y_pred_actual, mae, rmse

    def predict_future(self, steps=6):
        """Predict next N trading days (skip weekends), now generating 6 days"""
        current_sequence = self.X_test[-1].copy()
        predictions = []

        for _ in range(steps):
            next_pred = self.model.predict(current_sequence.reshape(1, -1))
            predictions.append(next_pred[0])
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = next_pred[0]

        predictions = np.array(predictions).reshape(-1, 1)
        return self.scaler.inverse_transform(predictions).flatten()

    def get_next_trading_days(self, last_date, n_days):
        """Generate next N trading days, starting from next Monday"""
        # Move to next Monday if last_date is Friday
        next_day = last_date + pd.Timedelta(days=1)
        while next_day.weekday() != 0:  # Monday = 0
            next_day += pd.Timedelta(days=1)

        # Generate next N weekdays
        future_dates = []
        while len(future_dates) < n_days:
            if next_day.weekday() < 5:  # Monday–Friday only
                future_dates.append(next_day)
            next_day += pd.Timedelta(days=1)
        return future_dates

    def create_combined_csv(self, y_test_actual, y_pred_actual, future_predictions, mae, rmse):
        """Combine test predictions and 6-day forecast into one CSV"""
        test_df = pd.DataFrame({
            'Date': self.test_dates,
            'Actual_High_Price': y_test_actual.flatten(),
            'Predicted_High_Price': y_pred_actual.flatten()
        })

        last_date = self.df['Date'].iloc[-1]
        future_dates = self.get_next_trading_days(last_date, len(future_predictions))
        future_df = pd.DataFrame({
            'Date': future_dates,
            'Actual_High_Price': [np.nan] * len(future_predictions),
            'Predicted_High_Price': future_predictions
        })

        combined_df = pd.concat([test_df, future_df], ignore_index=True)
        combined_df['Model_Type'] = 'Linear Regression (Daily)'
        combined_df['Lookback_Days'] = self.lookback
        combined_df['MAE'] = mae
        combined_df['RMSE'] = rmse

        combined_df.to_csv('tesla_daily_high_price_predictions_combined.csv', index=False)
        print("✓ Combined CSV saved as 'tesla_daily_high_price_predictions_combined.csv'")

        return future_df, future_dates

    def plot_results(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
        """Detailed visualization with improved clarity for future predictions"""
        plt.figure(figsize=(16, 10))
        
        # Plot actual and predicted data
        plt.plot(self.test_dates, y_test_actual, label='Actual High Price', color='blue', linewidth=2)
        plt.plot(self.test_dates, y_pred_actual, label='Predicted High Price', color='red', linewidth=2)
        
        # Scatter future predictions and label them
        plt.scatter(future_dates, future_predictions, color='green', s=120, edgecolors='black', linewidth=2, label='Next 6 Trading Days')
        
        # Annotate the future predictions for better visibility
        for i, txt in enumerate(future_predictions):
            plt.annotate(f"${txt:.2f}", (future_dates[i], future_predictions[i]), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color='black', fontweight='bold')

        # Title and axis labels
        plt.title('Tesla Daily High Price Prediction (Detailed)', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('High Price ($)', fontsize=12)
        
        # Grid and legend settings
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45, fontsize=10)
        
        # Adjust layout and save plot
        plt.tight_layout()
        plt.savefig('tesla_daily_price_predictions_detailed.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Detailed plot saved as 'tesla_daily_price_predictions_detailed.png'")

    def plot_last_20_and_future(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
            """Plot last 20 test data and future predictions combined separately."""
            plt.figure(figsize=(14, 8))

            # Plot only the last 20 test data points
            last_20_dates = self.test_dates[-20:]
            last_20_actual = y_test_actual[-20:]
            last_20_pred = y_pred_actual[-20:]

            plt.plot(last_20_dates, last_20_actual, label='Actual High Price (Last 20)', color='blue', linewidth=2)
            plt.plot(last_20_dates, last_20_pred, label='Predicted High Price (Last 20)', color='red', linewidth=2)

            # Scatter future predictions and label them
            plt.scatter(future_dates, future_predictions, color='green', s=120, edgecolors='black', linewidth=2, label='Next 6 Trading Days')

            # Annotate future predictions
            for i, txt in enumerate(future_predictions):
                plt.annotate(f"${txt:.2f}", (future_dates[i], future_predictions[i]), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color='black', fontweight='bold')

            # Title and axis labels
            plt.title('Tesla Daily High Price - Last 20 Test Days and Future Predictions', fontsize=14, fontweight='bold')
            plt.xlabel('Date', fontsize=12)
            plt.ylabel('High Price ($)', fontsize=12)

            # Legend and grid settings
            plt.legend(loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45, fontsize=10)

            # Adjust layout and save plot
            plt.tight_layout()
            plt.savefig('tesla_last_20_and_future_predictions.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Plot for last 20 test data and future predictions saved as 'tesla_last_20_and_future_predictions.png'")


    def plot_results_simple(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
        """Minimal clean plot"""
        plt.figure(figsize=(14, 8))
        plt.plot(self.test_dates, y_test_actual, label='Actual', color='blue', linewidth=2)
        plt.plot(self.test_dates, y_pred_actual, label='Predicted', color='red', linewidth=2)
        plt.scatter(future_dates, future_predictions, color='red', s=100, edgecolors='black', linewidth=1.5, label='Next 6 Trading Days')

        plt.title('Tesla Daily High Price Prediction (Simplified View)', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('High Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('tesla_daily_price_predictions_simple.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Simple plot saved as 'tesla_daily_price_predictions_simple.png'")

    def run_pipeline(self):
        print("=== TESLA DAILY PRICE PREDICTION PIPELINE STARTED ===\n")
        self.load_and_prepare_data()
        X, y, dates = self.prepare_sequences()
        self.split_data(X, y, dates)
        self.train_model()
        y_test_actual, y_pred_actual, mae, rmse = self.evaluate_model()
        future_predictions = self.predict_future(steps=6)  # Predicting 6 days now
        future_df, future_dates = self.create_combined_csv(y_test_actual, y_pred_actual, future_predictions, mae, rmse)
        self.plot_results(y_test_actual, y_pred_actual, future_predictions, future_dates)
        self.plot_results_simple(y_test_actual, y_pred_actual, future_predictions, future_dates)
        self.plot_last_20_and_future(y_test_actual, y_pred_actual, future_predictions, future_dates)

        print("\n=== PIPELINE COMPLETED SUCCESSFULLY ===")
        print(f"Next 6 prediction dates start from: {future_dates[0].strftime('%Y-%m-%d')} (Monday)")
        print(f"MAE=${mae:.2f}, RMSE=${rmse:.2f}")

# Execute
if __name__ == "__main__":
    predictor = TeslaDailyPricePredictor(data_path='tesla_daily_data.csv', lookback=20)
    predictor.run_pipeline()
