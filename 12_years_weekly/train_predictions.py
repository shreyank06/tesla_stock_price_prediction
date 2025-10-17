import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
import warnings
import sys

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class TeslaPricePredictor:
    def __init__(self, data_path='tesla_weekly_data_flipped.csv', lookback=50):
        self.data_path = data_path
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0.1, 0.9))
        self.model = LinearRegression()
        self.df = None
        self.X_train = None
        self.y_train = None
        
    def load_and_prepare_data(self):
        self.df = pd.read_csv(self.data_path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values('Date').reset_index(drop=True)
        
        return self.df
    
    def prepare_sequences(self):
        high_prices = self.df['High'].values.reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(high_prices)
        
        X, y = [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i-self.lookback:i, 0])
            y.append(scaled_data[i, 0])
            
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def train_model(self):
        self.model.fit(self.X_train, self.y_train)
        
    def plot_train_predictions_in_batches(self, batch_count=5):
        """
        Visualize the model's predictions on the training data in `batch_count` separate batches
        """
        # Make predictions on the training data
        y_train_pred = self.model.predict(self.X_train)
        
        # Inverse transform to original scale
        y_train_actual = self.scaler.inverse_transform(self.y_train.reshape(-1, 1))
        y_train_pred_actual = self.scaler.inverse_transform(y_train_pred.reshape(-1, 1))
        
        # Use correct indices (shifted by lookback)
        indices = range(self.lookback, self.lookback + len(y_train_actual))
        
        # Split the data into `batch_count` batches
        batch_size = len(y_train_actual) // batch_count
        for i in range(batch_count):
            start_idx = i * batch_size
            end_idx = (i + 1) * batch_size if (i + 1) < batch_count else len(y_train_actual)
            
            # Use shifted indices for correct alignment
            batch_indices = indices[start_idx:end_idx]
            batch_actual = y_train_actual[start_idx:end_idx]
            batch_pred = y_train_pred_actual[start_idx:end_idx]
            
            # Create a plot for each batch
            plt.figure(figsize=(20, 12))  # Larger figure to accommodate all labels
            
            # Plot lines
            actual_line = plt.plot(batch_indices, batch_actual, 
                     label='Actual High Price (Training Data)', color='blue', linewidth=2, marker='o', markersize=4)
            pred_line = plt.plot(batch_indices, batch_pred, 
                     label='Predicted High Price (Training Data)', color='red', linewidth=2, alpha=0.7, marker='s', markersize=4)
            
            # Add value labels with connection lines for EVERY SINGLE POINT
            for j in range(len(batch_indices)):
                week_idx = batch_indices[j]
                actual_val = batch_actual[j][0]
                pred_val = batch_pred[j][0]
                
                # Calculate vertical offset to avoid label overlap
                # Alternate between above and below to minimize overlap
                if j % 2 == 0:
                    actual_label_y_offset = 15
                    pred_label_y_offset = -15
                else:
                    actual_label_y_offset = -15
                    pred_label_y_offset = 15
                
                # Small horizontal offset to spread labels out
                horizontal_offset = (j % 3) * 2 - 2  # -2, 0, or 2
                
                # Label actual values (blue)
                plt.annotate(f'${actual_val:.1f}', 
                            (week_idx, actual_val),
                            textcoords="offset points",
                            xytext=(horizontal_offset, actual_label_y_offset),
                            ha='center',
                            fontsize=7,
                            color='blue',
                            alpha=0.9,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightblue', alpha=0.8, edgecolor='blue'))
                
                # Label predicted values (red)
                plt.annotate(f'${pred_val:.1f}', 
                            (week_idx, pred_val),
                            textcoords="offset points",
                            xytext=(horizontal_offset, pred_label_y_offset),
                            ha='center',
                            fontsize=7,
                            color='red',
                            alpha=0.9,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightcoral', alpha=0.8, edgecolor='red'))
                
                # Add vertical dotted line connecting actual and predicted points
                plt.plot([week_idx, week_idx], [actual_val, pred_val], 
                        'k--', alpha=0.4, linewidth=1, zorder=1)
                
                # Add small horizontal caps to the connection line
                cap_length = 0.15
                plt.plot([week_idx - cap_length, week_idx + cap_length], [actual_val, actual_val], 
                        'k-', alpha=0.4, linewidth=0.8, zorder=1)
                plt.plot([week_idx - cap_length, week_idx + cap_length], [pred_val, pred_val], 
                        'k-', alpha=0.4, linewidth=0.8, zorder=1)
                
                # Add error value in the middle of the connection line
                error = abs(actual_val - pred_val)
                mid_y = (actual_val + pred_val) / 2
                plt.annotate(f'Δ${error:.1f}', 
                            (week_idx, mid_y),
                            textcoords="offset points",
                            xytext=(0, 0),
                            ha='center',
                            fontsize=6,
                            color='green',
                            weight='bold',
                            bbox=dict(boxstyle='round,pad=0.1', facecolor='lightgreen', alpha=0.7))
            
            plt.title(f'Training Data Batch {i + 1}: Actual vs Predicted High Prices\n(All Points Labeled)', 
                     fontsize=14, fontweight='bold')
            plt.xlabel('Week Index')
            plt.ylabel('High Price ($)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Add comprehensive statistics box
            batch_errors = np.abs(batch_actual.flatten() - batch_pred.flatten())
            stats_text = (f'Batch {i+1} Statistics:\n'
                         f'Points: {len(batch_actual)}\n'
                         f'MAE: ${batch_errors.mean():.2f}\n'
                         f'Max Error: ${batch_errors.max():.2f}\n'
                         f'Min Error: ${batch_errors.min():.2f}\n'
                         f'Std Error: ${batch_errors.std():.2f}')
            
            plt.annotate(stats_text, 
                        xy=(0.02, 0.98), xycoords='axes fraction',
                        fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.9))
            
            plt.tight_layout()
            plt.savefig(f'tesla_train_predictions_batch_{i + 1}.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✓ Visualization saved as 'tesla_train_predictions_batch_{i + 1}.png' (showing all {len(batch_actual)} points)")
        
    def check_alignment(self, X, y, num_samples=5):
        """
        Visualize the alignment of input sequences X and corresponding targets y
        """
        for i in range(num_samples):
            # Select a sample from the training set
            x_sample = X[i]  # Shape: (lookback,)
            y_sample = y[i]  # Shape: (1,)
            
            # Inverse transform to original scale
            x_sample_actual = self.scaler.inverse_transform(x_sample.reshape(-1, 1)).flatten()
            y_sample_actual = self.scaler.inverse_transform(y_sample.reshape(-1, 1))[0][0]
            
            # Use correct indices
            input_indices = range(i, i + self.lookback)
            target_index = i + self.lookback
            
            plt.figure(figsize=(14, 8))
            
            # Plot input sequence with all points labeled
            plt.plot(input_indices, x_sample_actual, 'bo-', label='Input Sequence', linewidth=2, markersize=6)
            
            # Plot target value
            plt.scatter(target_index, y_sample_actual, color='red', s=100, label='Target Value', zorder=5)
            
            # Add value labels for EVERY input point
            for j, (idx, val) in enumerate(zip(input_indices, x_sample_actual)):
                plt.annotate(f'${val:.1f}', 
                            (idx, val),
                            textcoords="offset points",
                            xytext=(0,10),
                            ha='center',
                            fontsize=9,
                            color='blue',
                            weight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))
            
            # Add connection line from last input to target
            last_input_idx = input_indices[-1]
            last_input_val = x_sample_actual[-1]
            plt.plot([last_input_idx, target_index], [last_input_val, y_sample_actual], 
                    'g--', alpha=0.7, linewidth=2, label='Prediction Flow')
            
            # Label target value
            plt.annotate(f'Target: ${y_sample_actual:.1f}', 
                        (target_index, y_sample_actual),
                        textcoords="offset points",
                        xytext=(0,20),
                        ha='center',
                        fontsize=11,
                        color='red',
                        weight='bold',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightcoral', alpha=0.8))
            
            plt.axvline(x=target_index, color='red', linestyle='--', alpha=0.7, label='Prediction Point')
            plt.title(f'Alignment Check {i+1}: Input Sequence vs Target Value\n(All Points Labeled)')
            plt.xlabel('Week Index')
            plt.ylabel('High Price ($)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'alignment_check_{i+1}.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✓ Alignment check saved as 'alignment_check_{i+1}.png'")
            
    def run_pipeline(self):
        self.load_and_prepare_data()
        X, y = self.prepare_sequences()
        self.X_train, self.y_train = X, y
        self.train_model()
        self.plot_train_predictions_in_batches(batch_count=5)
        self.check_alignment(self.X_train, self.y_train, num_samples=5)
        
if __name__ == "__main__":
    predictor = TeslaPricePredictor(lookback=50)
    predictor.run_pipeline()