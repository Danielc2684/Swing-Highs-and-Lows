# NQ Futures: Swings + BOS + Order Block Zones (interactive HTML + CSV)
# ---------------------------------------------------------------------

from __future__  import annotations 

import os 
import numpy as np 
import pandas as pd 
import yfinance as yf 
import plotly.graph_objects as go

#---------------------------------------------------------------------
#Helpers
#---------------------------------------------------------------------
def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """ Fail fast if expected columns are missing."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Misiing columns: {missing}. Actual columns: {list(df.columns)}")
    

#---------------------------------------------------------------------
# Step 1: Download & normalize data
#---------------------------------------------------------------------
def download_data(symbol: str = "NQ=F", period: str = "30d", interval: str = "1h") -> pd.DataFrame:
    """
    Download OHLCV from Yahoo Finance and guarantee flat, 1-D columns. 
    Defaults: NQ futures, last 60 days, 1-hour bars.
    """
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError("No data returned - try a different period/interval combo.")
    
    # Flatten MultiIndex columns if present (yfinance somestimes reeturns them)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    # Keep canonical OHLCV
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    # If any of these are still DataFrames, collaspe to first sub column
    for c in ['Open', 'High', 'Low', 'Close', 'Volume']: 
           if isinstance(df[c], pd.DataFrame):
            df[c] = df[c].iloc[:, 0]

    df = df.dropna()
    df.index = pd.to_datetime(df.index, utc=True) #tz-aware is safer
    df = df.sort_index()
    _require_columns(df, ['Open', 'High', 'Low', 'Close', 'Volume'])
    return df

#---------------------------------------------------------------------
# Step 2: Swing highs / lows (window pivots)
#---------------------------------------------------------------------
def mark_swings(df: pd.DataFrame, left: int = 4, right: int = 4) -> pd.DataFrame:
    """
    Mark swing highs/lows:
    swing_high at i if High[i] is max in [i-left .. i .. i+right]
    swing_low  at i if Low[i]  is min in  [i-left .. i .. i+right]
    """
    _require_columns(df, ['High', 'Low'])
    highs = df['High'].to_numpy()
    lows = df['Low'].to_numpy()

    sh = np.zeros(len(df), dtype=bool)
    sl = np.zeros(len(df), dtype=bool)

    for i in range(left, len(df) - right):
        window_highs = highs[i - left: i + right + 1]
        window_lows  = lows[i  - left: i + right + 1]
        sh[i] = highs[i] == window_highs.max()
        sl[i] = lows[i]  == window_lows.min()

    out = df.copy()
    out['swing_high'] = sh
    out['swing_low']  = sl
    return out 

#---------------------------------------------------------------------
# BOS (Break of Structure)
#---------------------------------------------------------------------
def mark_bos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label each bar with:
        'up'   if Close > last swing high price
        'down' if Close < last swing low price
        'none' otherwise
    """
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
        if last_sh_val is not None and closes[i] > last_sh_val:
            bos[i] = 'up'
        elif last_sl_val is not None and closes[i] < last_sl_val:
            bos[i] = 'down'
        else:
            bos[i] = 'none'

    out = df.copy()
    out['bos'] = bos
    return out
#---------------------------------------------------------------------
# Order Block Zones
#---------------------------------------------------------------------
def _body_bounds(open_px: float, close_px: float) -> tuple[float, float]:
    lo, hi = sorted([open_px, close_px])
    """ Return (lower, upper) of candle body."""
    return lo, hi

def find_order_blocks(df: pd.DataFrame, lookback: int = 6, use_body_50: bool = False) ->  list[dict]:
    """
    For BOS up:
      - look back 'lookback' bars for the last bearish candle → bullish OB
      - zone = that candle's body; if use_body_50, use mid→high
    For BOS down:
      - look back 'lookback' bars for the last bullish candle → bearish OB
      - zone = that candle's body; if use_body_50, use low→mid
    Each zone extends forward until first bar overlaps it (mitigation).
    """
    _require_columns(df, ['Open', 'High', 'Low', 'Close', 'bos'])
    opens  = df['Open'].to_numpy()
    highs  = df['High'].to_numpy()
    lows   = df['Low'].to_numpy()
    closes = df['Close'].to_numpy()
    bos    = df['bos'].to_numpy()
    idx    = df.index

    n = len(df)
    obs: list[dict] = []

    for i in range(n):
        ev = bos[i]

        if ev == 'up':
            # Look back for last bearish candle
            start = max(0, i - lookback); chosen = None
            for k in range(i - 1, start - 1, -1):
                if closes[k] < opens[k]:  # bearish
                    chosen = k
                    break
            if chosen is not None:
                lo_body, hi_body = _body_bounds(opens[chosen], closes[chosen])
                if use_body_50:
                    mid = (lo_body + hi_body) / 2.0
                    y0, y1 = mid, hi_body
                else:
                    y0, y1 = lo_body, hi_body
                # Extend forward until first overlap
                touch = None
                for t in range(i + 1, n):
                    if (lows[t] <= y1) and (highs[t] >= y0):
                        touch = t
                        break

                obs.append(dict(
                    kind='bullish',
                    ob_index=chosen,
                    bos_index=i,
                    start=idx[chosen],
                    end=idx[touch] if touch is not None else idx[n - 1],
                    y0=float(y0), y1=float(y1),
                    mitigated=(touch is not None),
                    touch_index=touch
                ))
    return obs

# ──────────────────────────────────────────────────────────────────────────────
# Step 5: Plot candlesticks + swings + BOS + zones (Plotly HTML)
# ──────────────────────────────────────────────────────────────────────────────
def plpt_candlesticks_with_structure_and_zones(df: pd.DataFrame, 
                                                obs: list[dict],
                                                html_out: str = "nq_order_blocks.html") -> str:
    fig = go.Figure(data=[go.Candlestick(
        x=df.index,
        open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='Price',
    )])

    # Zones (Rectangles)
    for z in obs:
        color = "rgba(0, 200, 0, 0.22)" if z['kind'] == 'bullish' else "rgba(200, 0, 0, 0.22)"
        fig.add_shape(
            type="rect",
            x0=z['start'], x1=z['end'],
            y0=z['y0'], y1=z['y1'],
            line=dict(width=0),
            fillcolor=color,
            layer="below",
        )
    # Swings markers 
    if 'swing_high' in df.columns and df['swing_high'].any():
        fig.add_trace(go.Scatter(
            x=df.index[df['swing_high']],
            y=df.loc[df['swing_high'], 'High'],
            mode="markers",
            marker=dict(symbol="triangle-down", color="red", size=10),
            name="Swing Highs",
        ))

    if 'swing_low' in df.columns and df['swing_low'].any():
        fig.add_trace(go.Scatter(
            x=df.index[df['swing_low']],
            y=df.loc[df['swing_low'], 'Low'],
            mode="markers",
            marker=dict(symbol="triangle-up", color="green", size=10),
            name="Swing Lows",
        ))

    # BOS markers
    if 'bos' in df.columns:
        bos_up = df['bos'] == 'up'
        bos_dn = df['bos'] == 'down'
        if bos_up.any():
            fig.add_trace(go.Scatter(
                x=df.index[bos_up],
                y=df.loc[bos_up, 'Close'],
                mode="markers",
                marker=dict(symbol="arrow-up", color="blue", size=10),
                name="BOS Up",
            ))

        if bos_dn.any():
            fig.add_trace(go.Scatter(
                x=df.index[bos_dn],
                y=df.loc[bos_dn, 'Close'],
                mode="markers",
                marker=dict(symbol="arrow-down", color="orange", size=10),
                name="BOS Down",
            ))

    fig.update_layout(
        title="NQ Futures with Swings, BOS, and Order Block Zones",
        xaxis_title="Time",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        height=800,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
    ))

    fig.write_html(html_out)
    print(f"[✓] Saved interactive chart -> {html_out}")
    return html_out

# ──────────────────────────────────────────────────────────────────────────────
# Step 6: Save annotated data to CSV
# ──────────────────────────────────────────────────────────────────────────────
def export_zones_to_csv(obs: list[dict], csv_out: str = "nq_order_blocks.csv") -> str:
    df = pd.DataFrame(obs) if obs else pd.DataFrame(
        columns=['kind','ob_index','bos_index','start','end','y0','y1','mitigated','touch_index']
    )
    df.to_csv(csv_out, index=False)
    print(f"[✓] Saved zones CSV → {csv_out}")
    return csv_out


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1) Data (tune period/interval if needed)
    df = download_data(symbol="NQ=F", period="60d", interval="1h")

    # 2) Swings (increase left/right to reduce noise)
    df = mark_swings(df, left=4, right=4)

    # 3) BOS
    df = mark_bos(df)
    print("First 8 BOS events:")
    print(df.loc[df['bos'] != 'none', ['Close','bos']].head(8))

    # 4) Order Blocks
    zones = find_order_blocks(df, lookback=6, use_body_50=False)
    print(f"Detected zones: {len(zones)}")

    # 5) Plot & open (macOS)
    html_file = plpt_candlesticks_with_structure_and_zones(df, zones, html_out="nq_order_blocks.html")
    try:
        os.system(f'open "{html_file}"')
    except Exception:
        pass

    # 6) Export CSV
    export_zones_to_csv(zones, csv_out="nq_order_blocks.csv")