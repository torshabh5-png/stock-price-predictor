import pandas as pd
import numpy as np

def generate_stock_data():
    np.random.seed(42)
    days = 500
    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="B")

    mu = 0.0003
    sigma = 0.015
    returns = np.random.normal(mu, sigma, days)
    prices = 150.0 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        "Date":   dates,
        "Open":   np.round(prices * 0.99, 2),
        "High":   np.round(prices * 1.01, 2),
        "Low":    np.round(prices * 0.98, 2),
        "Close":  np.round(prices, 2),
        "Volume": np.random.randint(20_000_000, 80_000_000, days),
    })

    df.to_csv("stock_data.csv", index=False)
    print(f"[+] stock_data.csv created — {len(df)} rows")
    print(f"    Date range : {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"    Price range: ${df['Close'].min():.2f} – ${df['Close'].max():.2f}")

if __name__ == "__main__":
    generate_stock_data()