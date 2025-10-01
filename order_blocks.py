# orderblock.py - Step 1: Download and preview data 
# -----------------------------------------------------------
# we fetch Apple stocks and print the first few rows.

import pandas as pd 
import yfinance as yf

def download_data(symbol="AAPL", period="6mo", interval="1d"):
    """
    Downlaod OHLCV data from Yahoo finance.
    symbol: ticker (e.g., AAPL, SPY, NQ=F)
    period: how much history (e.g., 6mo, 1y, 2y)
    interval: candle size (e.g., 1d, 1h, 15m)
    """
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)

    if df is None or df.empty:
        raise ValueError("No data returned - try different period/intervals.")
   
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df.index = pd.to_datetime(df.index)
    return df

# --------------------------------------------------------------------
# Step 2: Mark swing highs and swing lows
#---------------------------------------------------------------------
def mark_swings(df, left=3, right=3):
    """
    Label each row as a wing high or swing low using a local-window rule.

    A 'swing high at index i means: High[i] is the highest value
    within the window [i-left, ..., i, ..., i+right].
    
    A 'swing low at index means: Low[i] is the lowest value
    within the window [i-left, ..., i ..., i+right].

    Parameters 
    -----------
    df : pandas.DataFrame with columns ['Open', 'High', 'Low', 'Close', 'Volume']
         and a DateTime index in ascending order.
    left : int number of bars to the LEFT required for confirmation
    right: int number of bars to the RIGHT required for confirmation

    Returns 
    --------
    df-out : same DAtaFrame with two new boolean columns: 
             - 'swing_high'
             - 'swing_low'  
    """
    import numpy as np 

    highs = df['High'].values
    lows  = df['Low'].values

    swing_high = np.zeros(len(df), dtype=bool)
    swing_low  = np.zeros(len(df), dtype=bool)

    # We can't confim a swing at the very beginning or end because 
    # we need 'left' bars before and 'right' bars after.
    for i in range (left, len(df) - right):
        #take the window around i (inclusive)
        window_highs= highs[i - left : i + right + 1]
        window_lows = lows[i  - left : i + right + 1]

        # rule: a swing high if the current high is the max in that window
        is_sh = highs[i] == window_highs.max()

        #rule: a swing low if the current low ius the min in that window
        is_sl = lows[i]  == window_lows.min()

        swing_high[i] = bool(is_sh)
        swing_low[i]  = bool(is_sl)

    # make a copy so we don't accidentally modify the original refernce
    df_out = df.copy()
    df_out['swing_high'] = swing_high
    df_out['swing_low']  = swing_low
    return df_out 
if __name__== "__main__":
    # Step 1: get some data 
    data = download_data("AAPL", "6mo", "1d")
    
    #Step 2: mark swings
    data = mark_swings(data, left=3, right=3)

    #Show a quick preivew of where swings were detected
    print("First 10 rows with any swing:")
    print(data[(data['swing_high'] | data['swing_low'])].head(10)[['High', 'Low', 'swing_high', 'swing_low']])
    
    # Count how many swings we found 
    print("\nCounts:")
    print("swing_high:", int(data['swing_high'].sum()))
    print("swing_low :", int(data['swing_low'].sum()))

import matplotlib.pyplot as plt

if __name__== "__main__":
    # Step 1: get some data 
    data = download_data("AAPL", "6mo", "1d")

    #Step 2: mark swings
    data = mark_swings(data, left=3, right=3)

    #Step 3: quick print check
    print("First 10 rows with any swing:")
    print(data[(['swing_high'] | data['swing_low'])].head(10)[['High', 'Low', 'swing_high', 'swing_low']])
    print("\nCounts:")
    print("swing_high:", int(data['swing_high'].sum()))
    print("swing_low :", int(data['swing_low'].sum()))

    #Step 4: Plot chart with swings
    plt.figure(figsize=(12,6))
    plt.plot(data.index, data['Close'], label="Close Price", color="black")

    # mark swing highs
    plt.scatter(
        data.index[data['swing_high']],
        data['High'][data['swing_high']],
        marker="v", color="red", s=80, label="Swing High"
    )

    # mark swing lows
    plt.scatter(
        data.index[data['swing_low']],
        data['Low'][data['swing_low']],
        marker="^", color="green", s=80, label="Swing Low"
    )

    plt.title("Swing Highs and Lows")
    plt.legend()
    plt.show()
