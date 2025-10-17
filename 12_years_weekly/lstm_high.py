import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
# Replaced LinearRegression with Keras imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
import sys

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class TeslaPricePredictor:
    """
    A class to load, prepare, train, and predict Tesla weekly prices using an LSTM model.
    The date logic has been corrected based on the user's convention: 
    A date D in the CSV corresponds to the week ending D + 1 week.
    """
    def __init__(self, data_path='tesla_weekly_data_flipped.csv', lookback=50, epochs=150, batch_size=32):
        self.data_path = data_path
        self.lookback = lookback
        # Increased epochs from 25 to 150 for better LSTM training
        self.epochs = epochs 
        self.batch_size = batch_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None  # Will be initialized as LSTM model
        self.df = None
        self.X = None # Full sequence set, now 3D
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.actual_test_end_dates = None # Stores corrected dates for test set
        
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
        """Create sequences for training and testing, reshaping X for LSTM"""
        high_prices = self.df['High'].values.reshape(-1, 1)
        dates = self.df['Date'].values
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(high_prices)
        
        # Create sequences: X[i] is the 50 prices before y[i]
        X, y, date_sequences = [], [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i-self.lookback:i, 0])
            y.append(scaled_data[i, 0])
            # date_sequences[i] holds the date index for y[i] (e.g., 09/28/2025)
            date_sequences.append(dates[i]) 
            
        X = np.array(X)
        y = np.array(y)
        
        # RESHAPE X for LSTM: [samples, time_steps, features]
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        print(f"\n=== SEQUENCE PREPARATION ===")
        print(f"X shape (3D for LSTM): {X.shape}")
        print(f"y shape: {y.shape}")
        
        return X, y, date_sequences
    
    def split_data(self, X, y, date_sequences, split_ratio=0.8):
        """Split data into training and testing sets and correct test date labels"""
        split_index = int(len(X) * split_ratio)
        
        self.X_train, self.X_test = X[:split_index], X[split_index:]
        self.y_train, self.y_test = y[:split_index], y[split_index:]
        
        # Raw dates corresponding to the *index* of the predicted week (D)
        raw_test_dates = date_sequences[split_index:]
        
        # CORRECTION: Calculate the *actual end date* of the predicted week (D + 1 week)
        actual_test_end_dates = pd.to_datetime(raw_test_dates) + pd.Timedelta(weeks=1)
        self.actual_test_end_dates = actual_test_end_dates
        
        print(f"\n=== DATA SPLITTING ===")
        print(f"Training samples: {self.X_train.shape[0]}")
        print(f"Testing samples: {self.X_test.shape[0]}")
        print(f"Test prediction labels end on: {actual_test_end_dates.min().strftime('%Y-%m-%d')} to {actual_test_end_dates.max().strftime('%Y-%m-%d')}")
        
        # Return the corrected dates for use in evaluation/plotting
        return actual_test_end_dates
    
    def train_model(self):
        """Define and train the LSTM model"""
        
        # Define the LSTM model architecture
        self.model = Sequential()
        # Layer 1: LSTM with 50 units, returns sequences for the next LSTM layer
        self.model.add(LSTM(units=50, return_sequences=True, 
                            input_shape=(self.lookback, 1)))
        self.model.add(Dropout(0.2))
        
        # Layer 2: LSTM with 50 units, returns final output
        self.model.add(LSTM(units=50, return_sequences=False))
        self.model.add(Dropout(0.2))
        
        # Output Layer: Dense layer for the single price prediction
        self.model.add(Dense(units=1)) 
        
        # Compile and train
        self.model.compile(optimizer='adam', loss='mean_squared_error')
        
        print(f"Starting LSTM model training for {self.epochs} epochs...")
        self.model.fit(self.X_train, self.y_train, 
                       epochs=self.epochs, 
                       batch_size=self.batch_size, 
                       verbose=0) # Set verbose=1 to see training progress
        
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
        
        print(f"\n=== MODEL PERFORMANCE (LSTM) ===")
        print(f"Mean Absolute Error: ${mae:.2f}")
        print(f"Root Mean Squared Error: ${rmse:.2f}")
        
        return y_test_actual, y_pred_actual, mae, rmse
    
    def predict_future(self, steps=3):
        """Predict future prices using iterative multi-step forecasting"""
        # self.X[-1] is the last 50-week sequence ending on the last historical date (09/28/2025)
        # Note: current_sequence is already 3D for LSTM
        current_sequence = self.X[-1].copy()
        predictions = []
        
        for _ in range(steps):
            # LSTM input shape must be (1, lookback, 1)
            next_pred_scaled = self.model.predict(current_sequence.reshape(1, self.lookback, 1), verbose=0)[0][0]
            predictions.append(next_pred_scaled)
            
            # Roll the window: drop the oldest value and append the new prediction
            # Reshape back to 1D for manipulation, then add the new value
            current_sequence_1d = current_sequence.flatten()
            current_sequence_1d = np.roll(current_sequence_1d, -1)
            current_sequence_1d[-1] = next_pred_scaled
            
            # Reshape back to the 3D sequence format for the next prediction
            current_sequence = current_sequence_1d.reshape(self.lookback, 1)

            
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_actual = self.scaler.inverse_transform(predictions)
        
        return predictions_actual.flatten()
    
    def create_future_predictions_df(self, future_predictions, mae, rmse):
        """Create DataFrame for future predictions (CORRECTED DATE LOGIC)"""
        # The last date in DF is D (e.g., 09/28/2025). The last covered week ends D + 1 week (10/05/2025).
        # The first prediction must be for the week ending D + 2 weeks (10/12/2025).
        last_date_in_df = self.df['Date'].iloc[-1]
        
        # Start i=2 to get 2 weeks, 3 weeks, 4 weeks after the last date in the DF.
        future_dates = [last_date_in_df + pd.Timedelta(weeks=i) 
                        for i in range(2, 2 + len(future_predictions))]
        
        future_df = pd.DataFrame({
            'Week_Number': [f'Week {i}' for i in range(1, len(future_predictions) + 1)],
            'Prediction_Date': future_dates,
            'Predicted_High_Price': future_predictions,
            'Prediction_Made_On': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Model_Type': 'LSTM', # Updated model name
            'Lookback_Weeks': self.lookback,
            'Model_MAE': mae,
            'Model_RMSE': rmse,
        })
        
        return future_df, future_dates
    
    def create_combined_predictions_df(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
        """Create combined DataFrame with test predictions and future predictions (CORRECTED DATE LOGIC)"""
        # Test predictions with errors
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
        """
        Create visualization of results.
        Note: test_dates here are the corrected actual end dates of the test periods.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # Plot 1: Test data comparison (Indexed by sample number)
        ax1.plot(y_test_actual, label='Actual High Price', color='blue', linewidth=2)
        ax1.plot(y_pred_actual, label='Predicted High Price', color='red', linewidth=2, alpha=0.8)
        ax1.set_title('Test Data: Actual vs Predicted High Prices (Week Index)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Week Index')
        ax1.set_ylabel('High Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Full timeline with predictions (Indexed by corrected Date)
        
        # Get the dates that correspond to the y-values (D + 1 week)
        historical_y_dates = self.df['Date'].iloc[self.lookback:].reset_index(drop=True) + pd.Timedelta(weeks=1)
        historical_y_values = self.df['High'].iloc[self.lookback:].reset_index(drop=True)

        ax2.plot(historical_y_dates, historical_y_values, label='Historical High Price (Actual Week End)', 
                 color='blue', alpha=0.7, linewidth=2)
        
        # Test predictions use the corrected test_dates passed from split_data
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
        
        ax2.set_title('Tesla Weekly High Price Prediction (LSTM)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date (Actual Week End)')
        ax2.set_ylabel('High Price ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('tesla_price_predictions_lstm_plot.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Visualization saved as 'tesla_price_predictions_lstm_plot.png'")
    
    def run_pipeline(self):
        """Execute the complete prediction pipeline"""
        print("=== TESLA PRICE PREDICTION PIPELINE STARTED (LSTM MODEL) ===\n")
        
        # Step 1: Load and prepare data
        self.load_and_prepare_data()
        
        # Step 2: Prepare sequences
        X, y, date_sequences = self.prepare_sequences()
        self.X = X  # Store the 3D sequences for future predictions
        
        # Step 3: Split data (returns corrected actual end dates for test)
        test_dates = self.split_data(X, y, date_sequences)
        self.split_index = int(len(X) * 0.8)  # Store split index
        
        # Step 4: Train model
        self.train_model()
        
        # Step 5: Evaluate model
        y_test_actual, y_pred_actual, mae, rmse = self.evaluate_model(test_dates)
        
        # Step 6: Make future predictions
        future_predictions = self.predict_future(steps=3)
        
        print(f"\n=== FUTURE PREDICTIONS ===")
        
        # Step 7: Create and save predictions DataFrames (uses corrected dates)
        future_df, future_dates = self.create_future_predictions_df(future_predictions, mae, rmse)
        combined_df = self.create_combined_predictions_df(y_test_actual, y_pred_actual, 
                                                         future_predictions, future_dates)
        
        print(f"First predicted week ends: {future_dates[0].strftime('%Y-%m-%d')}")
        for i, pred in enumerate(future_predictions, 1):
             print(f"Week {i} (ends {future_dates[i-1].strftime('%Y-%m-%d')}): ${pred:.2f}")

        # Save files
        future_df.to_csv('tesla_high_price_predictions_lstm.csv', index=False) # Updated file name
        combined_df.to_csv('tesla_combined_predictions_lstm.csv', index=False) # Updated file name
        
        print(f"\n=== FILES SAVED ===")
        print("✓ 'tesla_high_price_predictions_lstm.csv'")
        print("✓ 'tesla_combined_predictions_lstm.csv'")
        
        # Step 8: Create visualization
        self.plot_results(y_test_actual, y_pred_actual, future_predictions, 
                         future_dates, test_dates)
        
        # Final summary
        print(f"\n=== PIPELINE COMPLETED ===")
        print(f"Model Type: LSTM")
        print(f"Test data labels end on: {test_dates.min().strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')}")
        print(f"Historical data index ends: {self.df['Date'].iloc[-1].strftime('%Y-%m-%d')}")
        print(f"Model performance: MAE=${mae:.2f}, RMSE=${rmse:.2f}")

# Execute the pipeline
if __name__ == "__main__":
    # Note: Requires tensorflow/keras to be installed
    predictor = TeslaPricePredictor(lookback=50, epochs=150, batch_size=32)
    predictor.run_pipeline()