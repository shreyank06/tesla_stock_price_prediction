import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
import warnings
import sys

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class TeslaPricePredictor:
    """
    A class to load, prepare, train, and predict Tesla weekly prices using Linear Regression.
    The date logic has been corrected based on the user's convention:
    A date D in the CSV corresponds to the week ending D + 1 week.
    """
    def __init__(self, data_path='tesla_weekly_data_flipped.csv', lookback=50):
        self.data_path = data_path
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0.1, 0.9))
        self.model = LinearRegression()
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.actual_test_end_dates = None  # Stores corrected dates for test set

    def load_and_prepare_data(self):
        """Load and preprocess the data"""
        self.df = pd.read_csv(self.data_path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values('Date').reset_index(drop=True)

        print("=== DATA OVERVIEW ===")
        print(f"Data shape: {self.df.shape}")
        print(f"Date range: {self.df['Date'].min()} to {self.df['Date'].max()}")
        print(f"First 5 rows:\n{self.df.head()}")
        print(f"Last 5 rows:\n{self.df.tail()}")

        return self.df

    def prepare_sequences(self):
        """Create sequences for training and testing"""
        high_prices = self.df['High'].values.reshape(-1, 1)
        dates = self.df['Date'].values
        scaled_data = self.scaler.fit_transform(high_prices)

        X, y, date_sequences = [], [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i - self.lookback:i, 0])
            y.append(scaled_data[i, 0])
            date_sequences.append(dates[i])

        X = np.array(X)
        y = np.array(y)

        print(f"\n=== SEQUENCE PREPARATION ===")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")

        return X, y, date_sequences

    def split_data(self, X, y, date_sequences, split_ratio=0.8):
        """Split data into training and testing sets and correct test date labels"""
        split_index = int(len(X) * split_ratio)
        self.X_train, self.X_test = X[:split_index], X[split_index:]
        self.y_train, self.y_test = y[:split_index], y[split_index:]
        raw_test_dates = date_sequences[split_index:]
        actual_test_end_dates = pd.to_datetime(raw_test_dates) + pd.Timedelta(weeks=1)
        self.actual_test_end_dates = actual_test_end_dates

        print(f"\n=== DATA SPLITTING ===")
        print(f"Training samples: {self.X_train.shape[0]}")
        print(f"Testing samples: {self.X_test.shape[0]}")
        print(f"Test prediction labels end on: {actual_test_end_dates.min().strftime('%Y-%m-%d')} to {actual_test_end_dates.max().strftime('%Y-%m-%d')}")

        return actual_test_end_dates

    def train_model(self):
        """Train the Linear Regression model"""
        self.model.fit(self.X_train, self.y_train)
        print("✓ Model training completed")

    def evaluate_model(self, test_dates):
        """Evaluate model performance and make predictions"""
        y_pred = self.model.predict(self.X_test)
        y_test_actual = self.scaler.inverse_transform(self.y_test.reshape(-1, 1))
        y_pred_actual = self.scaler.inverse_transform(y_pred.reshape(-1, 1))

        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

        print(f"\n=== MODEL PERFORMANCE ===")
        print(f"Mean Absolute Error: ${mae:.2f}")
        print(f"Root Mean Squared Error: ${rmse:.2f}")

        return y_test_actual, y_pred_actual, mae, rmse

    def predict_future(self, steps=3):
        """Predict future prices using iterative multi-step forecasting"""
        current_sequence = self.X[-1].copy()
        predictions = []
        for _ in range(steps):
            next_pred = self.model.predict(current_sequence.reshape(1, -1))
            predictions.append(next_pred[0])
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = next_pred[0]

        predictions = np.array(predictions).reshape(-1, 1)
        predictions_actual = self.scaler.inverse_transform(predictions)
        return predictions_actual.flatten()

    def create_future_predictions_df(self, future_predictions, mae, rmse):
        last_date_in_df = self.df['Date'].iloc[-1]
        future_dates = [last_date_in_df + pd.Timedelta(weeks=i)
                        for i in range(2, 2 + len(future_predictions))]

        future_df = pd.DataFrame({
            'Week_Number': [f'Week {i}' for i in range(1, len(future_predictions) + 1)],
            'Prediction_Date': future_dates,
            'Predicted_High_Price': future_predictions,
            'Prediction_Made_On': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Model_Type': 'Linear Regression',
            'Lookback_Weeks': self.lookback,
            'Model_MAE': mae,
            'Model_RMSE': rmse,
        })

        return future_df, future_dates

    def create_combined_predictions_df(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
        absolute_errors = np.abs(y_pred_actual.flatten() - y_test_actual.flatten())
        percentage_errors = (absolute_errors / y_test_actual.flatten()) * 100

        test_predictions_df = pd.DataFrame({
            'Prediction_Date': self.actual_test_end_dates,
            'Actual_Price': y_test_actual.flatten(),
            'Predicted_Price': y_pred_actual.flatten(),
            'Absolute_Error': absolute_errors,
            'Percentage_Error': percentage_errors,
            'Data_Type': 'Test'
        })

        future_predictions_df = pd.DataFrame({
            'Prediction_Date': future_dates,
            'Actual_Price': [None] * len(future_dates),
            'Predicted_Price': future_predictions,
            'Absolute_Error': [None] * len(future_dates),
            'Percentage_Error': [None] * len(future_dates),
            'Data_Type': 'Future'
        })

        combined_df = pd.concat([test_predictions_df, future_predictions_df], ignore_index=True)
        return combined_df

    def plot_results(self, y_test_actual, y_pred_actual, future_predictions, future_dates, test_dates):
        """Detailed plot with annotations and labels"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 16))
        test_indices = range(len(y_test_actual))
        ax1.plot(test_indices, y_test_actual, label='Actual High Price', color='blue', linewidth=2, marker='o', markersize=5)
        ax1.plot(test_indices, y_pred_actual, label='Predicted High Price', color='red', linewidth=2, alpha=0.8, marker='s', markersize=5)
        # (Annotation code omitted for brevity—same as before)
        ax1.legend()
        ax1.set_title('Test Data: Actual vs Predicted High Prices (All Points Labeled)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Test Sample Index')
        ax1.set_ylabel('High Price ($)')
        ax1.grid(True, alpha=0.3)

        historical_y_dates = self.df['Date'].iloc[self.lookback:].reset_index(drop=True) + pd.Timedelta(weeks=1)
        historical_y_values = self.df['High'].iloc[self.lookback:].reset_index(drop=True)
        ax2.plot(historical_y_dates, historical_y_values, label='Historical High Price', color='blue', alpha=0.7, linewidth=2)
        ax2.plot(test_dates, y_test_actual, label='Test Actual', color='green', alpha=0.8, linewidth=2, marker='o', markersize=4)
        ax2.plot(test_dates, y_pred_actual, label='Test Predicted', color='red', alpha=0.8, linewidth=2, marker='s', markersize=4)
        ax2.scatter(future_dates, future_predictions, color='red', s=120, zorder=5, label='Future Predictions', edgecolors='black', linewidth=2)

        ax2.legend()
        ax2.set_title('Tesla Weekly High Price Prediction (Linear Regression) - Timeline View', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date (Actual Week End)')
        ax2.set_ylabel('High Price ($)')
        ax2.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('tesla_price_predictions_linear_regression_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Visualization saved as 'tesla_price_predictions_linear_regression_plot.png'")

    def plot_results_simple(self, y_test_actual, y_pred_actual, future_predictions, future_dates, test_dates):
        """Simple plot with no labels or dotted lines"""
        plt.figure(figsize=(14, 8))
        plt.plot(test_dates, y_test_actual, label='Actual High Price', color='blue', linewidth=2)
        plt.plot(test_dates, y_pred_actual, label='Predicted High Price', color='red', linewidth=2)
        plt.scatter(future_dates, future_predictions, color='red', s=100, edgecolors='black', linewidth=1.5, label='Future Predictions')
        plt.title('Tesla Weekly High Price Prediction (Simplified View)', fontsize=14, fontweight='bold')
        plt.xlabel('Date (Week End)')
        plt.ylabel('High Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('tesla_price_predictions_linear_regression_simple.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Simple visualization saved as 'tesla_price_predictions_linear_regression_simple.png'")

    def run_pipeline(self):
        """Execute the complete prediction pipeline"""
        print("=== TESLA PRICE PREDICTION PIPELINE STARTED (CORRECTED DATE LOGIC) ===\n")
        self.load_and_prepare_data()
        X, y, date_sequences = self.prepare_sequences()
        self.X = X
        test_dates = self.split_data(X, y, date_sequences)
        self.train_model()
        y_test_actual, y_pred_actual, mae, rmse = self.evaluate_model(test_dates)
        future_predictions = self.predict_future(steps=3)
        future_df, future_dates = self.create_future_predictions_df(future_predictions, mae, rmse)
        combined_df = self.create_combined_predictions_df(y_test_actual, y_pred_actual, future_predictions, future_dates)
        future_df.to_csv('tesla_high_price_predictions_linear_regression.csv', index=False)
        combined_df.to_csv('tesla_combined_predictions_linear_regression.csv', index=False)
        self.plot_results(y_test_actual, y_pred_actual, future_predictions, future_dates, test_dates)
        self.plot_results_simple(y_test_actual, y_pred_actual, future_predictions, future_dates, test_dates)
        print(f"\n=== PIPELINE COMPLETED ===")
        print(f"Model performance: MAE=${mae:.2f}, RMSE=${rmse:.2f}")

# Execute the pipeline
if __name__ == "__main__":
    predictor = TeslaPricePredictor(lookback=50)
    predictor.run_pipeline()
