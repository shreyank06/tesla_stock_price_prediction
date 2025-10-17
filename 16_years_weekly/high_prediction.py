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
#matplotlib.use('Agg')

class TeslaPricePredictor:
    def __init__(self, data_path='tesla_weekly_data_flipped.csv', lookback=50):
        self.data_path = data_path
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = LinearRegression()
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_and_prepare_data(self):
        """Load and preprocess the data"""
        # Load data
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
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(high_prices)
        
        # Create sequences
        X, y, date_sequences = [], [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i-self.lookback:i, 0])
            y.append(scaled_data[i, 0])
            date_sequences.append(dates[i])
            
        X = np.array(X)
        y = np.array(y)
        
        print(f"\n=== SEQUENCE PREPARATION ===")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        
        return X, y, date_sequences
    
    def split_data(self, X, y, date_sequences, split_ratio=0.8):
        """Split data into training and testing sets"""
        split_index = int(len(X) * split_ratio)
        
        self.X_train, self.X_test = X[:split_index], X[split_index:]
        self.y_train, self.y_test = y[:split_index], y[split_index:]
        test_dates = date_sequences[split_index:]
        
        print(f"\n=== DATA SPLITTING ===")
        print(f"Training samples: {self.X_train.shape[0]}")
        print(f"Testing samples: {self.X_test.shape[0]}")
        print(f"Test dates range: {test_dates[0]} to {test_dates[-1]}")
        
        return test_dates
    
    def train_model(self):
        """Train the Linear Regression model"""
        self.model.fit(self.X_train, self.y_train)
        print("✓ Model training completed")
        
    def evaluate_model(self, test_dates):
        """Evaluate model performance and make predictions"""
        # Make predictions
        y_pred = self.model.predict(self.X_test)
        
        # Inverse transform to original scale
        y_test_actual = self.scaler.inverse_transform(self.y_test.reshape(-1, 1))
        y_pred_actual = self.scaler.inverse_transform(y_pred.reshape(-1, 1))
        
        # Calculate metrics
        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        
        print(f"\n=== MODEL PERFORMANCE ===")
        print(f"Mean Absolute Error: ${mae:.2f}")
        print(f"Root Mean Squared Error: ${rmse:.2f}")
        
        return y_test_actual, y_pred_actual, mae, rmse
    
    def predict_future(self, steps=3):
        """Predict future prices"""
        last_sequence = self.X[-1]
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            next_pred = self.model.predict(current_sequence.reshape(1, -1))
            predictions.append(next_pred[0])
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = next_pred[0]
            
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_actual = self.scaler.inverse_transform(predictions)
        
        return predictions_actual.flatten()
    
    def create_future_predictions_df(self, future_predictions, mae, rmse):
        """Create DataFrame for future predictions"""
        last_date = self.df['Date'].iloc[-1]
        future_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, 4)]
        
        future_df = pd.DataFrame({
            'Week_Number': [f'Week {i}' for i in range(1, 4)],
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
        """Create combined DataFrame with test predictions and future predictions"""
        # Test predictions with errors
        absolute_errors = np.abs(y_pred_actual.flatten() - y_test_actual.flatten())
        percentage_errors = (absolute_errors / y_test_actual.flatten()) * 100
        
        test_predictions_df = pd.DataFrame({
            'Prediction_Date': self.df['Date'].iloc[self.split_index + self.lookback:self.split_index + self.lookback + len(y_test_actual)],
            'Actual_Price': y_test_actual.flatten(),
            'Predicted_Price': y_pred_actual.flatten(),
            'Absolute_Error': absolute_errors,
            'Percentage_Error': percentage_errors,
            'Data_Type': 'Test'
        })
        
        # Future predictions
        future_predictions_df = pd.DataFrame({
            'Prediction_Date': future_dates,
            'Actual_Price': [None] * len(future_dates),
            'Predicted_Price': future_predictions,
            'Absolute_Error': [None] * len(future_dates),
            'Percentage_Error': [None] * len(future_dates),
            'Data_Type': 'Future'
        })
        
        # Combine dataframes
        combined_df = pd.concat([test_predictions_df, future_predictions_df], ignore_index=True)
        
        return combined_df
    
    def plot_results(self, y_test_actual, y_pred_actual, future_predictions, future_dates, test_dates):
        """Create visualization of results"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # Plot 1: Test data comparison
        ax1.plot(y_test_actual, label='Actual High Price', color='blue', linewidth=2)
        ax1.plot(y_pred_actual, label='Predicted High Price', color='red', linewidth=2, alpha=0.8)
        ax1.set_title('Test Data: Actual vs Predicted High Prices', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Week Index')
        ax1.set_ylabel('High Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Full timeline with predictions
        ax2.plot(self.df['Date'], self.df['High'], label='Historical High Price', 
                color='blue', alpha=0.7, linewidth=2)
        ax2.plot(test_dates, y_test_actual, label='Test Actual', 
                color='green', alpha=0.8, linewidth=2)
        ax2.plot(test_dates, y_pred_actual, label='Test Predicted', 
                color='red', alpha=0.8, linewidth=2)
        
        # Add future predictions
        ax2.scatter(future_dates, future_predictions, color='red', s=120, 
                   zorder=5, label='Future Predictions', edgecolors='black', linewidth=2)
        
        # Annotate future predictions
        for i, (date, pred) in enumerate(zip(future_dates, future_predictions)):
            ax2.annotate(f'Week {i+1}\n${pred:.2f}', (date, pred), 
                        textcoords="offset points", xytext=(0,15), ha='center', 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8),
                        fontweight='bold')
        
        ax2.set_title('Tesla Weekly High Price Prediction (Linear Regression)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('High Price ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('tesla_price_predictions_linear_regression_plot.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Visualization saved as 'tesla_price_predictions_linear_regression_plot.png'")
    
    def run_pipeline(self):
        """Execute the complete prediction pipeline"""
        print("=== TESLA PRICE PREDICTION PIPELINE STARTED ===\n")
        
        # Step 1: Load and prepare data
        self.load_and_prepare_data()
        
        # Step 2: Prepare sequences
        X, y, date_sequences = self.prepare_sequences()
        self.X = X  # Store for future predictions
        
        # Step 3: Split data
        test_dates = self.split_data(X, y, date_sequences)
        self.split_index = int(len(X) * 0.8)  # Store split index
        
        # Step 4: Train model
        self.train_model()
        
        # Step 5: Evaluate model
        y_test_actual, y_pred_actual, mae, rmse = self.evaluate_model(test_dates)
        
        # Step 6: Make future predictions
        future_predictions = self.predict_future(steps=3)
        
        print(f"\n=== FUTURE PREDICTIONS ===")
        for i, pred in enumerate(future_predictions, 1):
            print(f"Week {i}: ${pred:.2f}")
        
        # Step 7: Create and save predictions DataFrames
        future_df, future_dates = self.create_future_predictions_df(future_predictions, mae, rmse)
        combined_df = self.create_combined_predictions_df(y_test_actual, y_pred_actual, 
                                                         future_predictions, future_dates)
        
        # Save files
        future_df.to_csv('tesla_high_price_predictions_linear_regression.csv', index=False)
        combined_df.to_csv('tesla_combined_predictions_linear_regression.csv', index=False)
        
        print(f"\n=== FILES SAVED ===")
        print("✓ 'tesla_high_price_predictions_linear_regression.csv'")
        print("✓ 'tesla_combined_predictions_linear_regression.csv'")
        
        # Step 8: Create visualization
        self.plot_results(y_test_actual, y_pred_actual, future_predictions, 
                         future_dates, test_dates)
        
        # Final summary
        print(f"\n=== PIPELINE COMPLETED ===")
        print(f"Test data range: {test_dates[0]} to {test_dates[-1]}")
        print(f"Historical data ends: {self.df['Date'].iloc[-1]}")
        print(f"Model performance: MAE=${mae:.2f}, RMSE=${rmse:.2f}")

# Execute the pipeline
if __name__ == "__main__":
    predictor = TeslaPricePredictor(lookback=50)
    predictor.run_pipeline()