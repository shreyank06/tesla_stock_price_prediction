import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dense, Dropout
from sklearn.model_selection import GridSearchCV
from scikeras.wrappers import KerasRegressor


class TeslaDailyPricePredictor:
    def __init__(self, data_path='tesla_daily_data.csv', lookback=30):
        self.data_path = data_path
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.X_train, self.y_train, self.X_test, self.y_test, self.test_dates = None, None, None, None, None
        self.mae, self.rmse, self.r2 = None, None, None
        self.df = None  # Initialize df attribute

    def clean_numeric_data(self, df):
        """Clean 'M' and 'B' values to numeric and remove non-numeric characters"""
        def convert(value):
            if isinstance(value, str):
                if 'M' in value:
                    return float(value.replace('M', '').strip()) * 1e6
                elif 'B' in value:
                    return float(value.replace('B', '').strip()) * 1e9
                elif '%' in value:
                    return float(value.replace('%', '').strip()) / 100  # Handle percentage columns
            try:
                return float(value)
            except ValueError:
                return value  # Return original value if it's not a valid number
        
        # Clean specific columns
        for col in ['Vol.', 'Change %']:  # Modify these column names as needed
            if col in df.columns:
                df[col] = df[col].apply(convert)
        return df

    def load_and_prepare_data(self):
        self.df = pd.read_csv(self.data_path)  # Store df as instance variable
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values('Date')

        # Clean the data
        self.df = self.clean_numeric_data(self.df)

        # Normalize the data
        data = self.df[['Open', 'High', 'Low', 'Vol.', 'Change %']].values
        self.scaler.fit(data)
        normalized_data = self.scaler.transform(data)

        # Create sequences
        X, y = [], []
        for i in range(self.lookback, len(normalized_data)):
            X.append(normalized_data[i - self.lookback:i, :-1])  # All features except Price
            y.append(normalized_data[i, -1])  # Price

        self.X_train, self.X_test = np.array(X[:-60]), np.array(X[-60:])
        self.y_train, self.y_test = np.array(y[:-60]), np.array(y[-60:])
        self.test_dates = pd.to_datetime(self.df['Date'].iloc[-60:])

        print(f"X_train shape: {self.X_train.shape}")
        print(f"y_train shape: {self.y_train.shape}")
        print(f"X_test shape: {self.X_test.shape}")
        print(f"y_test shape: {self.y_test.shape}")

    def build_lstm_model(self, units=64, dropout=0.2):
        model = Sequential()
        model.add(LSTM(units=units, input_shape=(self.lookback, self.X_train.shape[2])))
        model.add(Dropout(dropout))
        model.add(Dense(1))
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        return model

    def build_transformer_model(self, units=64, num_heads=4, dropout=0.2):
        model = Sequential()
        model.add(Dense(units, activation='relu', input_shape=(self.lookback, self.X_train.shape[2])))
        model.add(MultiHeadAttention(num_heads=num_heads, key_dim=units // num_heads))
        model.add(LayerNormalization())
        model.add(Dropout(dropout))
        model.add(Dense(1))
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        return model

    def inverse_transform_predictions(self, X_test_sequences, y_values):
        """
        Properly inverse transform predictions by reconstructing the original feature space
        """
        # Create dummy arrays with the original feature dimensions
        n_samples = len(y_values)
        dummy_features = np.zeros((n_samples, self.X_train.shape[2]))
        
        # Create the full feature array for inverse transformation
        full_features = np.zeros((n_samples, 5))  # 5 original features
        
        # We need to reconstruct what the original data would look like
        # Since we're predicting the last feature ('Change %'), we need to fill in the other features
        # For simplicity, we'll use the last available values for other features
        
        # Get the last feature values from the test sequences
        last_sequence_features = X_test_sequences[:, -1, :]  # Shape: (n_samples, 4 features)
        
        # Combine with the predicted target (Change %)
        full_features[:, :4] = last_sequence_features
        full_features[:, 4] = y_values
        
        # Inverse transform
        original_scale = self.scaler.inverse_transform(full_features)
        
        # Extract only the target column (Change %)
        return original_scale[:, 4]

    def train_and_evaluate(self, model_type='lstm', units=64, dropout=0.2, num_heads=4):
        if model_type == 'lstm':
            model = self.build_lstm_model(units=units, dropout=dropout)
        else:
            model = self.build_transformer_model(units=units, num_heads=num_heads, dropout=dropout)

        model.fit(self.X_train, self.y_train, epochs=50, batch_size=32, 
                 validation_data=(self.X_test, self.y_test), verbose=1)

        y_pred = model.predict(self.X_test).flatten()

        # Use the proper inverse transformation method
        y_test_actual = self.inverse_transform_predictions(self.X_test, self.y_test)
        y_pred_actual = self.inverse_transform_predictions(self.X_test, y_pred)

        self.mae = mean_absolute_error(y_test_actual, y_pred_actual)
        self.rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        self.r2 = r2_score(y_test_actual, y_pred_actual)

        print(f"MAE: {self.mae:.4f}")
        print(f"RMSE: {self.rmse:.4f}")
        print(f"R^2 Score: {self.r2:.4f}")

        return y_test_actual, y_pred_actual

    def tune_hyperparameters(self, model_type='lstm'):
        # Define the hyperparameter grid
        if model_type == 'lstm':
            param_grid = {
                'units': [32, 64, 128],
                'dropout': [0.1, 0.2, 0.3]
            }
        else:
            param_grid = {
                'units': [32, 64, 128],
                'num_heads': [2, 4, 8],
                'dropout': [0.1, 0.2, 0.3]
            }

        # Create the Keras regressor
        if model_type == 'lstm':
            model = KerasRegressor(build_fn=self.build_lstm_model, epochs=50, batch_size=32, verbose=0)
        else:
            model = KerasRegressor(build_fn=self.build_transformer_model, epochs=50, batch_size=32, verbose=0)

        # Perform grid search
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='r2')
        grid_search.fit(self.X_train, self.y_train)

        # Get the best hyperparameters
        best_params = grid_search.best_params_
        print(f"Best hyperparameters for {model_type.upper()} model: {best_params}")
        return best_params

    def predict_future(self, model, steps=6):
        """Predict next N trading days (skip weekends), now generating 6 days"""
        current_sequence = self.X_test[-1].copy()
        predictions = []

        for _ in range(steps):
            next_pred = model.predict(current_sequence.reshape(1, self.lookback, self.X_test.shape[2]))
            predictions.append(next_pred[0, 0])
            
            # Update the sequence for next prediction
            # Roll the sequence and replace the first element with new prediction
            current_sequence = np.roll(current_sequence, -1, axis=0)
            
            # Create a new feature vector with the prediction
            # We need to maintain the same feature dimensions
            new_features = np.zeros(self.X_test.shape[2])
            # For future predictions, we don't have actual features, so we'll use the prediction
            # This is a limitation of multivariate forecasting
            current_sequence[-1] = new_features

        predictions = np.array(predictions)
        
        # Inverse transform the predictions
        future_predictions_actual = self.inverse_transform_predictions(
            np.tile(self.X_test[-1:], (len(predictions), 1, 1)),  # Replicate the last sequence
            predictions
        )
        
        return future_predictions_actual

    def get_next_trading_days(self, last_date, n_days):
        """Generate next N trading days, starting from next Monday"""
        next_day = last_date + pd.Timedelta(days=1)
        while next_day.weekday() != 0:  # Monday = 0
            next_day += pd.Timedelta(days=1)

        future_dates = []
        while len(future_dates) < n_days:
            if next_day.weekday() < 5:  # Monday–Friday only
                future_dates.append(next_day)
            next_day += pd.Timedelta(days=1)
        return future_dates

    def create_combined_csv(self, y_test_actual, y_pred_actual, future_predictions, mae, rmse, r2, model_type):
        """Combine test predictions and 6-day forecast into one CSV"""
        test_df = pd.DataFrame({
            'Date': self.test_dates,
            'Actual_Price': y_test_actual,
            'Predicted_Price': y_pred_actual
        })

        last_date = self.df['Date'].iloc[-1]
        future_dates = self.get_next_trading_days(last_date, len(future_predictions))
        future_df = pd.DataFrame({
            'Date': future_dates,
            'Actual_Price': [np.nan] * len(future_predictions),
            'Predicted_Price': future_predictions
        })

        combined_df = pd.concat([test_df, future_df], ignore_index=True)
        combined_df['Model_Type'] = 'Multivariate LSTM (Daily)' if model_type == 'lstm' else 'Multivariate Transformer (Daily)'
        combined_df['Lookback_Days'] = self.lookback
        combined_df['MAE'] = mae
        combined_df['RMSE'] = rmse
        combined_df['R2'] = r2

        # Save combined CSV file
        combined_df.to_csv('tesla_multivariate_high_price_predictions.csv', index=False)
        print("Combined CSV with predictions saved as 'tesla_multivariate_high_price_predictions.csv'.")

    def plot_predictions(self, y_test_actual, y_pred_actual, future_predictions):
        """Plot test data predictions and future forecast"""
        plt.figure(figsize=(12, 6))

        # Plot actual vs predicted prices
        plt.subplot(1, 2, 1)
        plt.plot(self.test_dates, y_test_actual, label='Actual Price', color='blue')
        plt.plot(self.test_dates, y_pred_actual, label='Predicted Price', color='orange')
        plt.title("Test Data - Actual vs Predicted")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()

        # Plot future price predictions
        future_dates = self.get_next_trading_days(self.test_dates[-1], len(future_predictions))
        plt.subplot(1, 2, 2)
        plt.plot(future_dates, future_predictions, label='Predicted Future Price', color='green', marker='o')
        plt.title("Future Price Predictions")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()

        plt.tight_layout()
        plt.show()

# Example usage
if __name__ == "__main__":
    model_type = 'lstm'  # or 'transformer'
    predictor = TeslaDailyPricePredictor()
    predictor.load_and_prepare_data()

    # Train and evaluate the model
    y_test_actual, y_pred_actual = predictor.train_and_evaluate(model_type=model_type)

    # Predict future prices (next 6 trading days)
    model = predictor.build_lstm_model() if model_type == 'lstm' else predictor.build_transformer_model()
    # Retrain the model briefly to ensure it's trained
    model.fit(predictor.X_train, predictor.y_train, epochs=10, batch_size=32, verbose=0)
    future_predictions = predictor.predict_future(model)

    # Create combined CSV and plot predictions
    predictor.create_combined_csv(y_test_actual, y_pred_actual, future_predictions, 
                                predictor.mae, predictor.rmse, predictor.r2, model_type)
    predictor.plot_predictions(y_test_actual, y_pred_actual, future_predictions)

    # Optionally tune hyperparameters
    # best_params = predictor.tune_hyperparameters(model_type=model_type)