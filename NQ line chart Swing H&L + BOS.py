import pandas as pd 
import yfinance as yf
import numpy as np 
import matplotlib.pyplot as plt

def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Actual columns: {list(df.columns)}")

def download_data(symbol="NQ=F", period="30d", interval="1h"):
   
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)

    if df is None or df.empty:
        raise ValueError("No data returned - try different period/intervals.")
   
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df.index = pd.to_datetime(df.index)
    return df


def mark_swings(df: pd.DataFrame,left: int = 3, right: int = 3) -> pd.DataFrame:
    """
    'up'   when Close > last swing high
    'down' when Close < last swing low
    'none' otherwise
    """
    _require_columns(df, ['High', 'Low'])
    highs = df['High'].to_numpy()
    lows  = df['Low'].to_numpy()

    swing_high = np.zeros(len(df), dtype=bool)
    swing_low  = np.zeros(len(df), dtype=bool)

    for i in range (left, len(df) - right):
        window_highs = highs[i - left : i + right + 1]
        window_lows  = lows[i  - left : i + right + 1]
        swing_high[i] = highs[i] == window_highs.max()
        swing_low[i]  = lows[i]  == window_lows.min()


    out = df.copy()
    out['swing_high'] = swing_high
    out['swing_low']  = swing_low
    return out 

def detect_bos(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, ['High', 'Low', 'Close', 'swing_high', 'swing_low'])

    highs  = df['High'].to_numpy()
    lows   = df['Low'].to_numpy()
    closes = df['Close'].to_numpy()
    sh     = df['swing_high'].to_numpy(dtype=bool)
    sl     = df['swing_low'].to_numpy(dtype=bool) 

    bos = np.full(len(df), 'none', dtype=object)
    last_sh_val = None 
    last_sl_val = None

    for i in range(len(df)):
        if sh[i]:
            last_sh_val = highs[i]
        if sl[i]:
            last_sl_val = lows[i]

        if(last_sh_val is not None) and (closes[i] > last_sh_val):
             bos[i] = 'up'
        if (last_sl_val is not None) and (closes[i] < last_sl_val):
             bos[i] = 'down'

    out = df.copy()
    out['bos'] = bos
    return out


def new_func(mark_swings, data):
    data = mark_swings(data, left=4, right=4)
    return data

if __name__== "__main__":
    data = download_data("NQ=F", "30d", "1h")

    data = new_func(mark_swings, data)

    data = detect_bos(data)

    print("First 10 rows with any swing:")
    print(data[(['swing_high'] | data['swing_low'])].head(10)[['High', 'Low', 'swing_high', 'swing_low']])
    print("\nCounts:")
    print("swing_high:", int(data['swing_high'].sum()))
    print("swing_low :", int(data['swing_low'].sum()))
    print("First 15 BOS events:")
    print(data[data['bos'] != 'none'][['Close', 'bos']].head(15))

    plt.figure(figsize=(12,6))
    plt.plot(data.index, data['Close'], label="Close Price", color="black")

    plt.scatter(
        data.index[data['swing_high']],
        data['High'][data['swing_high']],
        marker="v", color="red", s=80, label="Swing High"
    )

    plt.scatter(
        data.index[data['swing_low']],
        data['Low'][data['swing_low']],
        marker="^", color="green", s=80, label="Swing Low"
    )

    plt.scatter(data.index[data['bos']=='up'], 
                data['Close'][data['bos']=='up'],
                marker="^", color="blue", s=100, label="BOS Up")


    plt.scatter(data.index[data['bos']=='down'],
                data['Close'][data['bos']=='down'],
                marker="v", color="purple", s=100, label="BOS Down")

    plt.title("Swing Highs and Lows")
    plt.legend()
    plt.show()
