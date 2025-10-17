import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('tesla_weekly_data.csv')

# Convert date column to datetime and set as index
df['Week_Ending'] = pd.to_datetime(df['Week_Ending'])
df = df.sort_values('Week_Ending').reset_index(drop=True)

# Convert volume from string to numeric (remove 'M' and convert to float)
df['Vol.'] = df['Vol.'].str.replace('M', '').astype(float)

# Convert Change % from string to numeric (remove '%' and convert to float)
df['Change %'] = df['Change %'].str.replace('%', '').astype(float)

# Feature selection - using all available features
features = ['Open', 'High', 'Low', 'Price', 'Vol.', 'Change %']
target = 'High'

# Create sequences for LSTM
def create_sequences(data, target_data, sequence_length=10):
    X, y = [], []
    for i in range(len(data) - sequence_length - 2):  # -2 because we predict 3 weeks ahead
        X.append(data[i:(i + sequence_length)])
        # Target: High price 3 weeks ahead
        y.append(target_data[i + sequence_length + 2])
    return np.array(X), np.array(y)

# Prepare the data
sequence_length = 12  # Using 12 weeks of historical data

# Scale the features with StandardScaler
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features])

# Scale the target separately
target_scaler = StandardScaler()
target_scaled = target_scaler.fit_transform(df[[target]])

# Create sequences
X, y = create_sequences(scaled_data, target_scaled, sequence_length)

# KFold Cross-validation setup
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Callback setup
early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
model_checkpoint = ModelCheckpoint('best_lstm_model.h5', monitor='val_loss', save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.0001, verbose=1)

# Cross-validation loop
fold = 1
for train_index, val_index in kf.split(X):
    print(f"\nTraining fold {fold}...")
    
    # Split the data into training and validation sets for the current fold
    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y[train_index], y[val_index]

    # Build Bidirectional LSTM model with L2 regularization and increased dropout
    model = Sequential([
        Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=l2(0.1)), input_shape=(X_train.shape[1], X_train.shape[2])),
        Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=l2(0.1))),
        Dropout(0.3),
        LSTM(32, kernel_regularizer=l2(0.1)),
        Dropout(0.3),
        Dense(16),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # Train the model for the current fold
    history = model.fit(
        X_train, y_train,
        epochs=500,
        batch_size=32,  # Adjusted batch size
        validation_data=(X_val, y_val),
        callbacks=[early_stopping, model_checkpoint, reduce_lr],
        verbose=1
    )
    
    # Load the best model for the current fold
    model.load_weights('best_lstm_model.h5')
    
    # Make predictions
    val_predictions = model.predict(X_val)
    
    # Inverse transform predictions
    val_predictions = target_scaler.inverse_transform(val_predictions)
    y_val_actual = target_scaler.inverse_transform(y_val.reshape(-1, 1))

    # Calculate metrics
    val_rmse = np.sqrt(mean_squared_error(y_val_actual, val_predictions))
    val_mae = mean_absolute_error(y_val_actual, val_predictions)
    
    print(f"Fold {fold} - Validation RMSE: {val_rmse:.2f}")
    print(f"Fold {fold} - Validation MAE: {val_mae:.2f}")

    fold += 1

# After cross-validation, you can train the final model on the entire dataset:
X_train_full, y_train_full = X, y

# Train the final model
final_model = Sequential([
    Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=l2(0.1)), input_shape=(X_train_full.shape[1], X_train_full.shape[2])),
    Dropout(0.3),
    Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=l2(0.1))),
    Dropout(0.3),
    LSTM(32, kernel_regularizer=l2(0.1)),
    Dropout(0.3),
    Dense(16),
    Dense(1)
])

final_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

history = final_model.fit(
    X_train_full, y_train_full,
    epochs=500,
    batch_size=32,
    validation_split=0.2,  # Using 20% of the data for validation
    callbacks=[early_stopping, model_checkpoint, reduce_lr],
    verbose=1
)

# Final evaluation and predictions
final_model.load_weights('best_lstm_model.h5')
train_predictions = final_model.predict(X_train_full)
train_predictions = target_scaler.inverse_transform(train_predictions)

# Plot training history
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('Model MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.show()

