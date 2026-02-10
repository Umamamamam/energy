"""
High-Accuracy Microgrid Energy Forecasting
Models: XGBoost, LSTM, Hybrid CNN-LSTM
All graphs auto-saved (including single comparison graph)
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Conv1D, MaxPooling1D, Flatten, concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import os
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# SETUP
# =====================================================
np.random.seed(42)
tf.random.set_seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("training_plots", exist_ok=True)

# =====================================================
# DATA GENERATION
# =====================================================
def generate_data(n=20000):
    hour = np.arange(n) % 24
    temp = 20 + 7*np.sin(2*np.pi*hour/24) + np.random.normal(0, 1.5, n)
    cloud = np.clip(np.random.beta(2, 5, n), 0, 1)

    solar = np.maximum(0, 90*np.sin((hour-6)*np.pi/12)*(1-cloud))
    wind = np.clip(np.random.normal(20, 5, n), 0, 40)

    demand = (
        55
        + 15*np.sin(2*np.pi*(hour-8)/24)
        + 0.5*np.abs(temp-22)
        + np.random.normal(0, 3, n)
    )

    df = pd.DataFrame({
        "hour_sin": np.sin(2*np.pi*hour/24),
        "hour_cos": np.cos(2*np.pi*hour/24),
        "temperature": temp,
        "cloud": cloud,
        "solar": solar,
        "wind": wind,
        "demand": demand
    })
    return df

data = generate_data()

# =====================================================
# PREPROCESSING
# =====================================================
X = data.drop("demand", axis=1).values
y = data["demand"].values.reshape(-1, 1)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

x_scaler = StandardScaler()
y_scaler = MinMaxScaler()

X_train = x_scaler.fit_transform(X_train)
X_test = x_scaler.transform(X_test)
y_train = y_scaler.fit_transform(y_train)
y_test = y_scaler.transform(y_test)

joblib.dump(x_scaler, "models/x_scaler.pkl")
joblib.dump(y_scaler, "models/y_scaler.pkl")

# =====================================================
# XGBOOST MODEL
# =====================================================
xgb = XGBRegressor(
    n_estimators=400,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    random_state=42
)

xgb.fit(X_train, y_train.ravel())
xgb_pred = xgb.predict(X_test)

xgb.save_model("models/xgboost_model.json")

# =====================================================
# SEQUENCE CREATION
# =====================================================
SEQ = 24
def make_seq(X, y):
    xs, ys = [], []
    for i in range(len(X) - SEQ):
        xs.append(X[i:i+SEQ])
        ys.append(y[i+SEQ])
    return np.array(xs), np.array(ys)

Xtr_seq, ytr_seq = make_seq(X_train, y_train)
Xte_seq, yte_seq = make_seq(X_test, y_test)

# =====================================================
# LSTM MODEL
# =====================================================
lstm = Sequential([
    LSTM(128, return_sequences=True, input_shape=Xtr_seq.shape[1:]),
    Dropout(0.2),
    LSTM(64),
    Dense(32, activation="relu"),
    Dense(1)
])

lstm.compile(optimizer=Adam(0.001), loss="mse", metrics=["mae"])

callbacks = [
    EarlyStopping(patience=6, restore_best_weights=True),
    ReduceLROnPlateau(patience=4, factor=0.5)
]

hist_lstm = lstm.fit(
    Xtr_seq, ytr_seq,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=0
)

lstm_pred = lstm.predict(Xte_seq)
lstm.save("models/lstm_model.h5")

# =====================================================
# HYBRID CNN–LSTM MODEL
# =====================================================
inp = Input(shape=Xtr_seq.shape[1:])
cnn = Conv1D(64, 3, activation="relu")(inp)
cnn = MaxPooling1D(2)(cnn)
cnn = Flatten()(cnn)

lstm_branch = LSTM(64)(inp)

merged = concatenate([cnn, lstm_branch])
dense = Dense(32, activation="relu")(merged)
out = Dense(1)(dense)

hybrid = Model(inp, out)
hybrid.compile(optimizer=Adam(0.001), loss="mse", metrics=["mae"])

hist_hybrid = hybrid.fit(
    Xtr_seq, ytr_seq,
    epochs=40,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=0
)

hyb_pred = hybrid.predict(Xte_seq)
hybrid.save("models/hybrid_model.h5")

# =====================================================
# SINGLE COMPARISON GRAPH (ALL MODELS + VALUES)
# =====================================================
SAMPLES = 300

y_true = y_scaler.inverse_transform(yte_seq[:SAMPLES])
xgb_inv = y_scaler.inverse_transform(xgb_pred[:SAMPLES].reshape(-1, 1))
lstm_inv = y_scaler.inverse_transform(lstm_pred[:SAMPLES])
hyb_inv = y_scaler.inverse_transform(hyb_pred[:SAMPLES])

def calc_metrics(y, p):
    return (
        mean_absolute_error(y, p),
        mean_squared_error(y, p, squared=False),
        r2_score(y, p)
    )

xgb_m = calc_metrics(y_true, xgb_inv)
lstm_m = calc_metrics(y_true, lstm_inv)
hyb_m = calc_metrics(y_true, hyb_inv)

plt.figure(figsize=(13, 6))
plt.plot(y_true, label="Actual Demand", color="black", linewidth=2)
plt.plot(xgb_inv, "--", label="XGBoost")
plt.plot(lstm_inv, "-.", label="LSTM")
plt.plot(hyb_inv, ":", label="Hybrid CNN–LSTM")

plt.title("Comparison of Energy Demand Forecasting Models", fontsize=14, fontweight="bold")
plt.xlabel("Time Steps")
plt.ylabel("Energy Demand (kW)")
plt.legend()
plt.grid(alpha=0.3)

text = (
    f"XGBoost → MAE={xgb_m[0]:.2f}, RMSE={xgb_m[1]:.2f}, R²={xgb_m[2]:.2f}\n"
    f"LSTM → MAE={lstm_m[0]:.2f}, RMSE={lstm_m[1]:.2f}, R²={lstm_m[2]:.2f}\n"
    f"Hybrid → MAE={hyb_m[0]:.2f}, RMSE={hyb_m[1]:.2f}, R²={hyb_m[2]:.2f}"
)

plt.gca().text(
    0.01, 0.98, text,
    transform=plt.gca().transAxes,
    fontsize=10,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
)

plt.tight_layout()
plt.savefig("training_plots/all_models_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

print("\n✅ ALL MODELS TRAINED")
print("✅ SINGLE COMPARISON GRAPH SAVED")
print("📁 training_plots/all_models_comparison.png")
print("\n" + "="*65)
print("MODEL PERFORMANCE SUMMARY (CMD OUTPUT)")
print("="*65)

print(f"{'Model':<25}{'MAE (kW)':<12}{'RMSE (kW)':<12}{'R²':<8}")
print("-"*65)

print(f"{'XGBoost':<25}{xgb_m[0]:<12.3f}{xgb_m[1]:<12.3f}{xgb_m[2]:<8.3f}")
print(f"{'LSTM':<25}{lstm_m[0]:<12.3f}{lstm_m[1]:<12.3f}{lstm_m[2]:<8.3f}")
print(f"{'Hybrid CNN-LSTM':<25}{hyb_m[0]:<12.3f}{hyb_m[1]:<12.3f}{hyb_m[2]:<8.3f}")

print("="*65)

# Optional: Accuracy-like percentage (for papers)
print("\nDerived Accuracy (R² × 100):")
print(f"XGBoost Accuracy : {xgb_m[2]*100:.2f}%")
print(f"LSTM Accuracy    : {lstm_m[2]*100:.2f}%")
print(f"Hybrid Accuracy  : {hyb_m[2]*100:.2f}%")
