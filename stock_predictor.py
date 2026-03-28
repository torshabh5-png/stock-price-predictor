import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")


# ── 1. LOAD DATA ──────────────────────────────────────────
def load_data(filepath):
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if "Close" not in df.columns and "Adj Close" in df.columns:
        df.rename(columns={"Adj Close": "Close"}, inplace=True)

    if "Close" not in df.columns:
        raise ValueError(f"No 'Close' column found. Columns: {list(df.columns)}")

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)
    print(f"[+] Loaded {len(df)} rows | {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ── 2. FEATURE ENGINEERING (no leakage) ──────────────────
def engineer_features(df):
    df = df.copy()

    # Days since start (time index)
    df["days"] = (df["Date"] - df["Date"].min()).dt.days

    # Rolling features based on PAST data only
    df["ma_5"]       = df["Close"].shift(1).rolling(5).mean()
    df["ma_20"]      = df["Close"].shift(1).rolling(20).mean()
    df["std_10"]     = df["Close"].shift(1).rolling(10).std()
    df["momentum"]   = df["Close"].shift(1) - df["Close"].shift(6)
    df["prev_close"] = df["Close"].shift(1)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[+] Features ready | {len(df)} rows")
    return df


# ── 3. TRAIN MODEL ────────────────────────────────────────
def train_model(df, test_size=0.2):
    feature_cols = ["days", "ma_5", "ma_20", "std_10", "momentum", "prev_close"]
    X = df[feature_cols].values
    y = df["Close"].values

    # Chronological split — no shuffle!
    split = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = df["Date"].iloc[split:].values

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print("\n── Model Evaluation ──────────────────────")
    print(f"   MAE  : ${mae:.2f}")
    print(f"   RMSE : ${rmse:.2f}")
    print(f"   R²   : {r2:.4f}")
    print("──────────────────────────────────────────\n")

    return model, feature_cols, y_test, y_pred, dates_test


# ── 4. FORECAST ───────────────────────────────────────────
def forecast(df, model, feature_cols, horizon=30):
    future_prices = []
    future_dates  = []

    # Work from a copy we can extend
    history = df["Close"].tolist()
    last_date = df["Date"].iloc[-1]
    start_day = df["days"].iloc[-1]

    for i in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=i)
        day_idx   = start_day + i

        prev_close = history[-1]
        ma_5       = np.mean(history[-5:])
        ma_20      = np.mean(history[-20:])
        std_10     = np.std(history[-10:])
        momentum   = history[-1] - history[-6] if len(history) >= 6 else 0

        features = np.array([[day_idx, ma_5, ma_20, std_10, momentum, prev_close]])
        pred     = model.predict(features)[0]

        future_prices.append(round(float(pred), 2))
        future_dates.append(next_date)
        history.append(pred)

    forecast_df = pd.DataFrame({"Date": future_dates, "Predicted_Close": future_prices})
    print(f"[+] Forecast: {horizon} days ahead")
    print(f"    First: ${future_prices[0]:.2f}  ({future_dates[0].date()})")
    print(f"    Last : ${future_prices[-1]:.2f}  ({future_dates[-1].date()})")
    return forecast_df


# ── 5. PLOT ───────────────────────────────────────────────
def plot_results(df, y_test, y_pred, dates_test, forecast_df, ticker="STOCK"):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(f"{ticker} — Linear Regression Stock Price Predictor",
                 fontsize=14, fontweight="bold")

    # Chart 1: Actual vs Predicted
    ax1 = axes[0]
    ax1.plot(df["Date"], df["Close"],
             color="#2196F3", linewidth=1.2, label="Full history")
    ax1.plot(dates_test, y_test,
             color="#4CAF50", linewidth=1.5, label="Actual (test)")
    ax1.plot(dates_test, y_pred,
             color="#F44336", linewidth=1.5, linestyle="--", label="Predicted (test)")
    ax1.set_title("Actual vs Predicted — Test Set")
    ax1.set_ylabel("Price (USD)")
    ax1.legend()
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # Chart 2: Forecast
    ax2 = axes[1]
    recent = df.tail(90)
    ax2.plot(recent["Date"], recent["Close"],
             color="#2196F3", linewidth=1.5, label="Recent history")
    ax2.plot(forecast_df["Date"], forecast_df["Predicted_Close"],
             color="#F44336", linewidth=2, linestyle="--",
             marker="o", markersize=3, label="Forecast")

    std  = float(df["Close"].rolling(20).std().iloc[-1])
    days = np.arange(len(forecast_df))
    band = std * (1 + days * 0.05)
    ax2.fill_between(
        forecast_df["Date"],
        forecast_df["Predicted_Close"] - band,
        forecast_df["Predicted_Close"] + band,
        color="#F44336", alpha=0.1, label="Confidence band"
    )
    ax2.axvline(df["Date"].iloc[-1], color="gray",
                linestyle=":", linewidth=1, label="Today")
    ax2.set_title(f"Forecast — Next {len(forecast_df)} Days")
    ax2.set_ylabel("Price (USD)")
    ax2.legend()
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    plt.savefig("stock_prediction_results.png", dpi=150, bbox_inches="tight")
    print("[+] Chart saved → stock_prediction_results.png")
    plt.show()


# ── 6. MAIN ───────────────────────────────────────────────
def main():
    CSV_FILE      = "stock_data.csv"
    TICKER        = "AAPL"
    TEST_SIZE     = 0.20
    FORECAST_DAYS = 30

    print(f"\n{'='*45}")
    print(f"  Stock Price Predictor  |  {TICKER}")
    print(f"{'='*45}\n")

    df          = load_data(CSV_FILE)
    df_feat     = engineer_features(df)
    model, feature_cols, \
    y_test, y_pred, dates_test = train_model(df_feat, test_size=TEST_SIZE)

    forecast_df = forecast(df_feat, model, feature_cols, horizon=FORECAST_DAYS)
    plot_results(df, y_test, y_pred, dates_test, forecast_df, ticker=TICKER)

    forecast_df.to_csv("forecast_output.csv", index=False)
    print("[+] Forecast saved → forecast_output.csv")

if __name__ == "__main__":
    main()