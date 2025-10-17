import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
import warnings
import sys

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class TeslaPricePredictor:
    """
    An improved class to predict Tesla weekly prices with better features and models.
    """
    def __init__(self, data_path='tesla_weekly_data_flipped.csv', lookback=50, model_type='xgboost'):
        self.data_path = data_path
        self.lookback = lookback
        self.model_type = model_type
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Initialize selected model
        if model_type == 'xgboost':
            self.model = XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:  # ridge regression as fallback
            self.model = Ridge(alpha=1.0)
            
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.actual_test_end_dates = None
        
    def create_technical_indicators(self, prices):
        """Create technical indicators from price data"""
        df_temp = pd.DataFrame({'price': prices})
        
        # Moving averages
        df_temp['sma_10'] = df_temp['price'].rolling(window=10).mean()
        df_temp['sma_20'] = df_temp['price'].rolling(window=20).mean()
        df_temp['sma_50'] = df_temp['price'].rolling(window=50).mean()
        
        # Price vs moving averages
        df_temp['price_vs_sma_10'] = (df_temp['price'] - df_temp['sma_10']) / df_temp['sma_10']
        df_temp['price_vs_sma_20'] = (df_temp['price'] - df_temp['sma_20']) / df_temp['sma_20']
        
        # Momentum indicators
        df_temp['momentum_5'] = df_temp['price'].pct_change(5)
        df_temp['momentum_10'] = df_temp['price'].pct_change(10)
        
        # Volatility
        df_temp['volatility_10'] = df_temp['price'].rolling(window=10).std()
        df_temp['volatility_20'] = df_temp['price'].rolling(window=20).std()
        
        # Support/Resistance levels (simplified)
        df_temp['resistance_20'] = df_temp['price'].rolling(window=20).max()
        df_temp['support_20'] = df_temp['price'].rolling(window=20).min()
        
        # Fill NaN values with forward fill, then backward fill
        df_temp = df_temp.ffill().bfill()
        
        return df_temp
    
    def create_temporal_features(self, dates):
        """Create time-based features"""
        date_series = pd.to_datetime(dates)
        
        temporal_features = pd.DataFrame({
            'month_sin': np.sin(2 * np.pi * date_series.month / 12),
            'month_cos': np.cos(2 * np.pi * date_series.month / 12),
            'quarter': date_series.quarter,
            'month': date_series.month,
            'year': date_series.year
        })
        
        return temporal_features
    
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
    
    def prepare_sequences_with_features(self):
        """Create sequences with enhanced features"""
        high_prices = self.df['High'].values
        dates = self.df['Date'].values
        
        # Create technical indicators
        tech_indicators = self.create_technical_indicators(high_prices)
        temporal_features = self.create_temporal_features(dates)
        
        # Combine all features
        feature_columns = [col for col in tech_indicators.columns if col != 'price']
        all_features = pd.concat([tech_indicators[feature_columns], temporal_features], axis=1)
        
        # Handle any remaining NaN values
        all_features = all_features.ffill().bfill()
        
        print(f"Feature columns: {list(all_features.columns)}")
        
        # Create sequences with multiple features
        X, y, date_sequences = [], [], []
        
        for i in range(self.lookback, len(high_prices)):
            # Get price sequence
            price_sequence = high_prices[i-self.lookback:i]
            
            # Get feature sequence (flatten all features for the lookback window)
            feature_sequence = all_features.iloc[i-self.lookback:i].values.flatten()
            
            # Combine price sequence with other features
            combined_sequence = np.concatenate([price_sequence, feature_sequence])
            
            X.append(combined_sequence)
            y.append(high_prices[i])
            date_sequences.append(dates[i])
            
        X = np.array(X)
        y = np.array(y)
        
        print(f"\n=== ENHANCED SEQUENCE PREPARATION ===")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"Number of features per sequence: {X.shape[1]}")
        
        return X, y, date_sequences
    
    def split_and_scale_data(self, X, y, date_sequences, split_ratio=0.8):
        """Split data and scale features and targets separately"""
        split_index = int(len(X) * split_ratio)
        
        # Split features
        X_train_raw, X_test_raw = X[:split_index], X[split_index:]
        
        # Scale features using training data only
        self.X_train = self.feature_scaler.fit_transform(X_train_raw)
        self.X_test = self.feature_scaler.transform(X_test_raw)
        
        # Scale targets using training data only
        self.y_train = self.target_scaler.fit_transform(y[:split_index].reshape(-1, 1)).flatten()
        self.y_test = self.target_scaler.transform(y[split_index:].reshape(-1, 1)).flatten()
        
        # Date handling (same as before)
        raw_test_dates = date_sequences[split_index:]
        actual_test_end_dates = pd.to_datetime(raw_test_dates) + pd.Timedelta(weeks=1)
        self.actual_test_end_dates = actual_test_end_dates
        
        print(f"\n=== DATA SPLITTING & SCALING ===")
        print(f"Training samples: {self.X_train.shape[0]}")
        print(f"Testing samples: {self.X_test.shape[0]}")
        print(f"Feature dimension: {self.X_train.shape[1]}")
        print(f"Test prediction labels end on: {actual_test_end_dates.min().strftime('%Y-%m-%d')} to {actual_test_end_dates.max().strftime('%Y-%m-%d')}")
        
        return actual_test_end_dates
    
    def train_model(self):
        """Train the selected model"""
        print(f"Training {self.model_type} model...")
        self.model.fit(self.X_train, self.y_train)
        print("✓ Model training completed")
        
        # Show feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            print(f"Model has feature importance capability")
        
    def evaluate_model(self, test_dates):
        """Evaluate model performance with additional metrics"""
        # Make predictions
        y_pred_scaled = self.model.predict(self.X_test)
        
        # Inverse transform to original scale
        y_test_actual = self.target_scaler.inverse_transform(self.y_test.reshape(-1, 1))
        y_pred_actual = self.target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))
        
        # Calculate metrics
        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        
        # Additional metrics
        mape = np.mean(np.abs((y_test_actual - y_pred_actual) / y_test_actual)) * 100
        
        # Direction accuracy
        if len(y_test_actual) > 1:
            direction_actual = np.diff(y_test_actual.flatten()) > 0
            direction_pred = np.diff(y_pred_actual.flatten()) > 0
            direction_accuracy = np.mean(direction_actual == direction_pred) * 100
        else:
            direction_accuracy = 0
        
        print(f"\n=== MODEL PERFORMANCE ===")
        print(f"Model Type: {self.model_type}")
        print(f"Mean Absolute Error: ${mae:.2f}")
        print(f"Root Mean Squared Error: ${rmse:.2f}")
        print(f"Mean Absolute Percentage Error: {mape:.2f}%")
        print(f"Direction Accuracy: {direction_accuracy:.2f}%")
        
        # Compare with naive baseline (predict last value)
        naive_predictions = np.roll(y_test_actual, 1)
        naive_predictions[0] = y_test_actual[0]  # Handle first element
        naive_mae = mean_absolute_error(y_test_actual, naive_predictions)
        print(f"Naive Model (last value) MAE: ${naive_mae:.2f}")
        print(f"Improvement over naive: {((naive_mae - mae) / naive_mae * 100):.1f}%")
        
        return y_test_actual, y_pred_actual, mae, rmse, mape, direction_accuracy
    
    def prepare_prediction_sequence(self):
        """Prepare the final sequence for future predictions"""
        high_prices = self.df['High'].values
        dates = self.df['Date'].values
        
        # Recreate features for the entire dataset
        tech_indicators = self.create_technical_indicators(high_prices)
        temporal_features = self.create_temporal_features(dates)
        
        feature_columns = [col for col in tech_indicators.columns if col != 'price']
        all_features = pd.concat([tech_indicators[feature_columns], temporal_features], axis=1)
        all_features = all_features.ffill().bfill()
        
        # Get the last sequence
        i = len(high_prices)
        price_sequence = high_prices[i-self.lookback:i]
        feature_sequence = all_features.iloc[i-self.lookback:i].values.flatten()
        current_sequence = np.concatenate([price_sequence, feature_sequence])
        
        # Scale using the feature scaler
        current_sequence_scaled = self.feature_scaler.transform(current_sequence.reshape(1, -1))
        
        return current_sequence_scaled.flatten(), all_features
    
    def predict_future(self, steps=3):
        """Predict future prices using enhanced features"""
        current_sequence, all_features = self.prepare_prediction_sequence()
        predictions = []
        
        # We'll need to update features for each prediction step
        last_sequence = current_sequence.copy()
        
        for step in range(steps):
            # Predict next value
            next_pred_scaled = self.model.predict(last_sequence.reshape(1, -1))[0]
            predictions.append(next_pred_scaled)
            
            # For the next iteration, we would need to update our feature set
            # This is simplified - in practice, you'd update technical indicators
            if step < steps - 1:
                # Roll the sequence and update with prediction
                # This is a simplification - proper implementation would update all features
                last_sequence = np.roll(last_sequence, -1)
                last_sequence[-1] = next_pred_scaled  # Simplified update
        
        # Convert predictions back to original scale
        predictions_actual = self.target_scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        )
        
        return predictions_actual.flatten()
    
    def create_future_predictions_df(self, future_predictions, mae, rmse, mape, direction_accuracy):
        """Create DataFrame for future predictions"""
        last_date_in_df = self.df['Date'].iloc[-1]
        
        future_dates = [last_date_in_df + pd.Timedelta(weeks=i) 
                        for i in range(2, 2 + len(future_predictions))]
        
        future_df = pd.DataFrame({
            'Week_Number': [f'Week {i}' for i in range(1, len(future_predictions) + 1)],
            'Prediction_Date': future_dates,
            'Predicted_High_Price': future_predictions,
            'Prediction_Made_On': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Model_Type': self.model_type.upper(),
            'Lookback_Weeks': self.lookback,
            'Model_MAE': mae,
            'Model_RMSE': rmse,
            'Model_MAPE': mape,
            'Direction_Accuracy': direction_accuracy
        })
        
        return future_df, future_dates
    
    def create_combined_predictions_df(self, y_test_actual, y_pred_actual, future_predictions, future_dates):
        """Create combined DataFrame with test predictions and future predictions"""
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
        """Create visualization of results"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # Plot 1: Test data comparison
        ax1.plot(y_test_actual, label='Actual High Price', color='blue', linewidth=2)
        ax1.plot(y_pred_actual, label='Predicted High Price', color='red', linewidth=2, alpha=0.8)
        ax1.set_title(f'Test Data: Actual vs Predicted High Prices ({self.model_type.upper()})', 
                     fontsize=14, fontweight='bold')
        ax1.set_xlabel('Week Index')
        ax1.set_ylabel('High Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Full timeline with predictions
        historical_y_dates = self.df['Date'].iloc[self.lookback:].reset_index(drop=True) + pd.Timedelta(weeks=1)
        historical_y_values = self.df['High'].iloc[self.lookback:].reset_index(drop=True)

        ax2.plot(historical_y_dates, historical_y_values, label='Historical High Price', 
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
        
        ax2.set_title(f'Tesla Weekly High Price Prediction ({self.model_type.upper()})', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date (Actual Week End)')
        ax2.set_ylabel('High Price ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'tesla_price_predictions_{self.model_type}_plot.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Visualization saved as 'tesla_price_predictions_{self.model_type}_plot.png'")
    
    def run_pipeline(self):
        """Execute the complete prediction pipeline"""
        print(f"=== TESLA PRICE PREDICTION PIPELINE STARTED ({self.model_type.upper()}) ===\n")
        
        # Step 1: Load and prepare data
        self.load_and_prepare_data()
        
        # Step 2: Prepare sequences with enhanced features
        X, y, date_sequences = self.prepare_sequences_with_features()
        
        # Step 3: Split and scale data
        test_dates = self.split_and_scale_data(X, y, date_sequences)
        
        # Step 4: Train model
        self.train_model()
        
        # Step 5: Evaluate model
        y_test_actual, y_pred_actual, mae, rmse, mape, direction_accuracy = self.evaluate_model(test_dates)
        
        # Step 6: Make future predictions
        future_predictions = self.predict_future(steps=3)
        
        print(f"\n=== FUTURE PREDICTIONS ===")
        
        # Step 7: Create and save predictions DataFrames
        future_df, future_dates = self.create_future_predictions_df(
            future_predictions, mae, rmse, mape, direction_accuracy
        )
        combined_df = self.create_combined_predictions_df(
            y_test_actual, y_pred_actual, future_predictions, future_dates
        )
        
        print(f"First predicted week ends: {future_dates[0].strftime('%Y-%m-%d')}")
        for i, pred in enumerate(future_predictions, 1):
             print(f"Week {i} (ends {future_dates[i-1].strftime('%Y-%m-%d')}): ${pred:.2f}")

        # Save files
        future_df.to_csv(f'tesla_high_price_predictions_{self.model_type}.csv', index=False)
        combined_df.to_csv(f'tesla_combined_predictions_{self.model_type}.csv', index=False)
        
        print(f"\n=== FILES SAVED ===")
        print(f"✓ 'tesla_high_price_predictions_{self.model_type}.csv'")
        print(f"✓ 'tesla_combined_predictions_{self.model_type}.csv'")
        
        # Step 8: Create visualization
        self.plot_results(y_test_actual, y_pred_actual, future_predictions, 
                         future_dates, test_dates)
        
        # Final summary
        print(f"\n=== PIPELINE COMPLETED ===")
        print(f"Model: {self.model_type.upper()}")
        print(f"Test data range: {test_dates.min().strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')}")
        print(f"Performance: MAE=${mae:.2f}, RMSE=${rmse:.2f}, MAPE={mape:.2f}%")

# Execute the pipeline with different models
if __name__ == "__main__":
    # Try different models
    models_to_try = ['xgboost', 'random_forest', 'ridge']
    
    for model in models_to_try:
        print(f"\n{'='*60}")
        print(f"RUNNING WITH MODEL: {model.upper()}")
        print(f"{'='*60}")
        
        try:
            predictor = TeslaPricePredictor(lookback=50, model_type=model)
            predictor.run_pipeline()
        except Exception as e:
            print(f"Error with {model}: {e}")
            continue