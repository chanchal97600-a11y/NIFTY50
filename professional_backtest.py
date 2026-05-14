import yfinance as yf
import pandas as pd
import numpy as np

# =========================
# RSI
# =========================
def rsi(series, length=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


# =========================
# MACD
# =========================
def macd(series):
    ema_fast = series.ewm(span=12).mean()
    ema_slow = series.ewm(span=26).mean()

    macd_line = ema_fast - ema_slow
    signal = macd_line.ewm(span=9).mean()
    hist = macd_line - signal

    return hist


# =========================
# DATA
# =========================
print("Downloading data...")

df = yf.download("^NSEI", interval="15m", period="60d", progress=False)

if df.empty:
    print("No data")
    exit()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[['Open','High','Low','Close']].dropna()

# =========================
# INDICATORS
# =========================
df["RSI"] = rsi(df["Close"])
df["MACD_HIST"] = macd(df["Close"])

df["SMA50"] = df["Close"].rolling(50).mean()
df["SMA200"] = df["Close"].rolling(200).mean()

df["ATR"] = (df["High"] - df["Low"]).rolling(14).mean()

df.dropna(inplace=True)

# =========================
# STRATEGY SETTINGS
# =========================
TP_MULT = 1.8
SL_MULT = 1.0

trades = []
position = None

# =========================
# BACKTEST LOOP
# =========================
for i in range(1, len(df)):

    price = df["Close"].iloc[i]
    high = df["High"].iloc[i]
    low = df["Low"].iloc[i]

    r = df["RSI"].iloc[i]
    r_prev = df["RSI"].iloc[i-1]

    sma50 = df["SMA50"].iloc[i]
    sma200 = df["SMA200"].iloc[i]

    hist = df["MACD_HIST"].iloc[i]
    atr = df["ATR"].iloc[i]

    prev_high = df["High"].iloc[i-1]

    # =========================
    # TIME FILTER (intraday logic optional)
    # =========================
    # You can activate if needed:
    # hour = df.index[i].hour
    # if hour < 9 or hour > 15:
    #     continue

    # =========================
    # ENTRY CONDITIONS
    # =========================
    buy_signal = (
        sma50 > sma200 and              # trend filter
        45 <= r <= 65 and              # RSI zone
        r > r_prev and                 # momentum
        hist > 0 and                   # MACD bullish
        price > prev_high              # breakout confirmation
    )

    # =========================
    # ENTRY
    # =========================
    if position is None and buy_signal:

        entry = price

        tp = entry + (TP_MULT * atr)
        sl = entry - (SL_MULT * atr)

        position = {
            "entry": entry,
            "tp": tp,
            "sl": sl,
            "be_moved": False
        }

    # =========================
    # EXIT MANAGEMENT
    # =========================
    elif position is not None:

        # Break-even rule
        if not position["be_moved"] and price >= position["entry"] + 100:
            position["sl"] = position["entry"]
            position["be_moved"] = True

        # TP hit
        if price >= position["tp"]:
            trades.append(["WIN", position["entry"], price, price - position["entry"]])
            position = None

        # SL hit
        elif price <= position["sl"]:
            trades.append(["LOSS", position["entry"], price, price - position["entry"]])
            position = None


# =========================
# RESULTS
# =========================
result = pd.DataFrame(trades, columns=["Result","Entry","Exit","PnL"])

print("\n==============================")
print("PROFESSIONAL OPTIMIZED STRATEGY RESULT")
print("==============================")

if result.empty:
    print("No trades")
else:

    print(result.tail(10))

    total = len(result)
    wins = len(result[result["Result"] == "WIN"])
    losses = len(result[result["Result"] == "LOSS"])

    print("\nTotal Trades:", total)
    print("Wins:", wins)
    print("Losses:", losses)
    print("Win Rate:", round(wins/total*100, 2), "%")

    print("Net Points:", result["PnL"].sum())