# -*- coding: utf-8 -*-
"""
02_features_new.py
==================
Six new features that fill genuine gaps in the original signal set.

  Feature 10 — Put/Call Ratio      : behavioral sentiment
  Feature 11 — Realized Vol Ratio  : model-free vol acceleration
  Feature 12 — TED / HYG-LQD      : fast daily credit stress
  Feature 13 — Market Breadth      : internal market structure
  Feature 14 — MACD Histogram      : momentum and trend inflection
  Feature 15 — SKEW Index          : quiet tail-risk buildup

Requires: features_original.pkl (produced by 01_features_original.py)
Produces: features_new.pkl

Dependencies:
  pip install yfinance pandas-datareader
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas_datareader.data as web
import pickle

# Load VIX features from previous file (rv_ratio is derived from them)
with open("features_data/features_original.pkl", "rb") as f:
    orig = pickle.load(f)

features = orig["features"]   # contains 'level', 'change', 'spike'


# ============================================================
# NEW FEATURE 10: PUT/CALL RATIO (Behavioral Sentiment)
# ============================================================
"""
The Put/Call ratio measures the volume of put options traded relative to
call options. A high ratio means real money is being spent on downside
protection — a behavioral confirmation of stress that complements the
price-based VIX signal.

Source: Two CBOE CSV files, concatenated:
  - pcratioarchive (already downloaded in prior runs): 1995-09-29 to 2004-01-02
  - equitypc.csv (equity-only, consistent methodology): 2006-11-01 to 2019-10-04
    URL: https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv

Note on indexpcarchive.csv: this file measures INDEX options put/call ratios,
which average ~1.4 vs ~0.65 for equity — a completely different product.
It is not used here.

Coverage gap and merge decision
---------------------------------
The equitypc file currently ends 2019-10-04. Including PCR in the main merge
would drop everything after 2019, losing the COVID crash (March 2020) and the
2022 bear market — the two most recent and important stress episodes.

For that reason, PCR is saved to the pkl but EXCLUDED from the main merge.
It is available for sub-period analysis (e.g., 2006-2019 only) or as an
additional feature once a more current source is found.

To update the equitypc file: re-download from the URL above — CBOE updates
it periodically. Once it covers through at least 2022, set PCR_IN_MERGE = True
below to include it automatically.
"""

import requests
from io import BytesIO

PCR_IN_MERGE = False   # Set True once equitypc.csv covers through 2022+

def load_equitypc(path_or_url):
    """
    Parse a CBOE equitypc CSV file (equity put/call ratio).
    Accepts either a local file path or a URL.
    File format: 2 header rows to skip, then DATE, CALL, PUT, TOTAL, P/C Ratio.
    """
    if path_or_url.startswith("http"):
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(path_or_url, headers=headers, timeout=15)
        r.raise_for_status()
        raw = BytesIO(r.content)
    else:
        raw = path_or_url

    df = pd.read_csv(raw, skiprows=2, encoding="latin1")
    df.columns = ["date", "call", "put", "total", "pc_ratio"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["pc_ratio"] = pd.to_numeric(df["pc_ratio"], errors="coerce")
    df = df.dropna(subset=["date", "pc_ratio"])
    df = df.set_index("date").sort_index()
    weekly = df["pc_ratio"].resample("W-FRI").mean().rename("put_call_ratio")
    return weekly


# --- Try loading equitypc ---
# First check for a local file (manually downloaded), then try the URL.
equity_url = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv"

try:
    try:
        pcr_equity = load_equitypc("equitypc.csv")
        print(f"equitypc loaded from local file: "
              f"{pcr_equity.index[0].date()} to {pcr_equity.index[-1].date()}")
    except FileNotFoundError:
        print("equitypc.csv not found locally, trying URL...")
        pcr_equity = load_equitypc(equity_url)
        print(f"equitypc loaded from URL: "
              f"{pcr_equity.index[0].date()} to {pcr_equity.index[-1].date()}")

    # Combine with the old archive (1995-2004) already in features_original.pkl.
    # The two series use comparable equity P/C methodology (mean ~0.65-0.69).
    # There is a natural gap 2004-2006 between the archive end and equitypc start;
    # rather than forward-filling 2 years of stale data across that gap,
    # we simply use equitypc from 2006 onward as a clean standalone series.
    pcr_w = pcr_equity.to_frame()

    end_year = pcr_w.index[-1].year
    if end_year < 2022:
        print(f"\n  WARNING: equitypc ends {pcr_w.index[-1].date()}.")
        print(f"  Coverage through {end_year} excludes recent crisis periods.")
        print(f"  PCR_IN_MERGE is set to {PCR_IN_MERGE} — PCR will be saved but")
        print(f"  excluded from the main merge until the file is updated.")
        print(f"  Re-download equitypc.csv from: {equity_url}")
        print(f"  Once it reaches 2022+, set PCR_IN_MERGE = True above.")
        pcr_w.attrs["incomplete"] = True
    else:
        pcr_w.attrs["incomplete"] = False

    print(f"\nPut/Call Ratio preview:")
    print(pcr_w.head())

    plt.figure(figsize=(12, 4))
    plt.plot(pcr_w.index, pcr_w["put_call_ratio"])
    plt.axhline(1.0, color='red', linestyle='--', alpha=0.5, label='P/C = 1.0 (fear threshold)')
    plt.title("Put/Call Ratio (Equity, CBOE) — Weekly")
    plt.ylabel("Put/Call Ratio")
    plt.legend()
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"Put/Call Ratio failed: {e}")
    pcr_w = pd.DataFrame()


# ============================================================
# NEW FEATURE 11: REALIZED VOLATILITY RATIO (Short / Long Window)
# ============================================================
"""
This is a model-free, directly observed measure of volatility acceleration.
We compute:
  - 5-week realized volatility  (short-run)
  - 26-week realized volatility (long-run)
  - Ratio = short / long

When the ratio rises sharply above 1.0, short-run volatility has exceeded
the long-run baseline — a concrete signal that something structural has
changed, regardless of the absolute level of volatility.

The ratio form is self-normalizing: it does not matter whether we are in
a generally calm decade (2010s) or a volatile one (2000s). The ratio
captures relative acceleration, which is what regime transitions look like.

Derived entirely from VIX log-level data already downloaded in File 01,
so no new data source is needed.
"""

realized_vol_short = features["level"].rolling(5).std()   # 5-week window
realized_vol_long  = features["level"].rolling(26).std()  # 26-week window
rv_ratio = (realized_vol_short / realized_vol_long).rename("rv_ratio")

plt.figure(figsize=(12, 4))
plt.plot(rv_ratio.index, rv_ratio)
plt.axhline(1.0, color='red', linestyle='--', alpha=0.5, label='Ratio = 1.0 (acceleration threshold)')
plt.title("Realized Volatility Ratio (5-week / 26-week) — Weekly")
plt.ylabel("RV Ratio")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# NEW FEATURE 12: TED SPREAD / CREDIT STRESS (Fast Credit Channel)
# ============================================================
"""
The TED spread measures funding stress in the interbank lending market.
When it widens, banks are charging each other more to lend — a direct
signal that credit markets are seizing up.

This fills the same conceptual role as DELTA-UPR in Layer 2, but at
weekly resolution instead of monthly, giving the model a fast-reacting
credit stress signal alongside the fast-reacting VIX signal.

Key historical case: in 2008, the TED spread blew out weeks before
equity volatility fully exploded. A weekly credit signal catches this
in time; monthly UPR does not.

Source: FRED (TEDRATE — TED Spread). Available from 1986.
We take the Friday close each week and compute a first difference.

Fallback: If TEDRATE is unavailable (FRED discontinued it in 2023),
we construct a proxy using the HYG/LQD ratio:
  HYG = iShares High Yield Corporate Bond ETF
  LQD = iShares Investment Grade Corporate Bond ETF
When high-yield bonds fall relative to investment-grade, this ratio
declines — a convenient credit stress signal from Yahoo Finance.
"""

try:
    ted = web.DataReader("TEDRATE", "fred", start="1990-01-01")
    ted.columns = ["ted_spread"]
    ted_w = ted.resample("W-FRI").last()
    ted_w["delta_ted"] = ted_w["ted_spread"].diff()
    print("TED Spread preview:")
    print(ted_w.head())

    plt.figure(figsize=(12, 4))
    plt.plot(ted_w.index, ted_w["ted_spread"])
    plt.title("TED Spread — Interbank Credit Stress (Weekly)")
    plt.ylabel("TED Spread (bps)")
    plt.grid(True)
    plt.show()

    credit_stress = ted_w[["ted_spread", "delta_ted"]]

except Exception as e:
    print(f"TED Spread unavailable ({e}). Falling back to HYG/LQD ratio.")

    hyg = yf.download("HYG", start="2007-01-01")
    lqd = yf.download("LQD", start="2007-01-01")
    if isinstance(hyg.columns, pd.MultiIndex):
        hyg.columns = hyg.columns.droplevel(1)
    if isinstance(lqd.columns, pd.MultiIndex):
        lqd.columns = lqd.columns.droplevel(1)

    hyg_w = hyg["Close"].resample("W-FRI").last()
    lqd_w = lqd["Close"].resample("W-FRI").last()
    hyg_lqd = (hyg_w / lqd_w).rename("hyg_lqd_ratio")
    delta_hyg_lqd = hyg_lqd.diff().rename("delta_hyg_lqd")
    credit_stress = pd.concat([hyg_lqd, delta_hyg_lqd], axis=1)

    plt.figure(figsize=(12, 4))
    plt.plot(hyg_lqd.index, hyg_lqd)
    plt.title("HYG/LQD Ratio — Credit Stress Proxy (Weekly)")
    plt.ylabel("HYG / LQD")
    plt.grid(True)
    plt.show()


# ============================================================
# NEW FEATURE 13: MARKET BREADTH (% Stocks Above 200-Day MA)
# ============================================================
"""
Breadth measures whether market strength or weakness is broad or narrow.
A market index can hold up while only a small fraction of its constituents
are healthy — a structurally fragile state that VIX, EGARCH, and MOVE all
fail to capture because those are index-level signals.

Example: a reading of 30% means 70% of stocks are already below their
200-day moving average. Even if the index is only down slightly (because
a handful of large-cap stocks are propping it up), this is an advanced
warning of broad deterioration.

XGBoost can learn the combination rule: "index stable + breadth collapsing
= elevated regime risk." This was particularly diagnostic in 2022.

Source: We use a basket of 20 sector-representative S&P 500 tickers from
Yahoo Finance as a proxy. A more rigorous implementation would use all 500
constituents, but this proxy captures the same regime dynamic and runs fast.
"""

breadth_tickers = [
    "AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX",
    "JNJ", "PFE", "PG", "KO", "WMT", "HD",
    "CAT", "GE", "NEE", "DUK", "AMT", "PLD",
    "AMZN", "GOOGL"
]

print("Downloading breadth constituents...")
raw_prices = yf.download(breadth_tickers, start="2000-01-01", progress=False)["Close"]
if isinstance(raw_prices.columns, pd.MultiIndex):
    raw_prices.columns = raw_prices.columns.droplevel(0)

ma200 = raw_prices.rolling(200).mean()
above_200 = (raw_prices > ma200).astype(int)
breadth_daily = above_200.mean(axis=1)   # fraction above their 200-day MA each day

breadth_weekly = breadth_daily.resample("W-FRI").last().rename("breadth_pct_above_200d")

plt.figure(figsize=(12, 4))
plt.plot(breadth_weekly.index, breadth_weekly * 100)
plt.axhline(50, color='orange', linestyle='--', alpha=0.5, label='50% threshold')
plt.axhline(30, color='red',    linestyle='--', alpha=0.5, label='30% stress threshold')
plt.title("Market Breadth — % of Sample Stocks Above 200-Day MA (Weekly)")
plt.ylabel("% Above 200d MA")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# NEW FEATURE 14: MACD HISTOGRAM (Momentum and Trend Inflection)
# ============================================================
"""
MACD (Moving Average Convergence Divergence) captures the momentum
structure of the market trend — specifically whether a trend is
accelerating or starting to lose steam.

The existing signals are almost entirely level and volatility based.
MACD adds a different texture: it measures whether the market is
mechanically trending or rolling over, which is orthogonal to how
volatile things are.

Construction (all on weekly SPY closes):
  - Fast EMA:   12-week exponential moving average
  - Slow EMA:   26-week exponential moving average
  - MACD line:  fast - slow
  - Signal line: 9-week EMA of the MACD line
  - Histogram:  MACD line - signal line

We use the histogram as the feature. Its sign tells you direction; its
magnitude tells you momentum strength. A crossover from positive to
negative historically precedes regime deterioration.

Paper reference: the 2025 Data Science and Finance paper found MACD
scored meaningfully in both XGBoost and Bagging feature importance scores.

Source: SPY via Yahoo Finance.
"""

spy = yf.download("SPY", start="1993-01-01", progress=False)
if isinstance(spy.columns, pd.MultiIndex):
    spy.columns = spy.columns.droplevel(1)

spy_w = spy["Close"].resample("W-FRI").last()

macd_fast   = spy_w.ewm(span=12, adjust=False).mean()
macd_slow   = spy_w.ewm(span=26, adjust=False).mean()
macd_line   = macd_fast - macd_slow
macd_signal = macd_line.ewm(span=9, adjust=False).mean()
macd_hist   = (macd_line - macd_signal).rename("macd_hist")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].plot(spy_w.index, spy_w, color='black', linewidth=0.8)
axes[0].set_title("SPY Weekly Close")
axes[0].set_ylabel("Price ($)")
axes[1].bar(macd_hist.index, macd_hist,
            color=macd_hist.apply(lambda x: '#e5f5e0' if x >= 0 else '#fee5d9'),
            width=5)
axes[1].axhline(0, color='black', linewidth=0.5)
axes[1].set_title("MACD Histogram (12/26/9 weeks) — Momentum Signal")
axes[1].set_ylabel("MACD Histogram")
plt.tight_layout()
plt.show()


# ============================================================
# NEW FEATURE 15: SKEW INDEX (Quiet Tail-Risk Buildup)
# ============================================================
"""
The CBOE SKEW Index measures how expensive deep out-of-the-money put
options are relative to at-the-money options. A high SKEW reading means
large institutional investors are paying a premium to hedge against a
crash scenario that has not yet shown up in headline volatility.

This is the key distinction from VIX:
  - VIX is high when everyone can already see stress.
  - SKEW is high when sophisticated investors are quietly positioning
    before the stress becomes visible.

When SKEW is elevated but VIX is still low, it signals quiet institutional
hedging — exactly the kind of early-warning signal that makes the XGBoost
layer valuable as a complement to the HMM rather than a duplicate.
The 2018 Q4 selloff and parts of the 2022 drawdown showed elevated SKEW
well before VIX fully reacted.

Source: Yahoo Finance (^SKEW). Available from around 1990.
We use the weekly close level (not differenced) because SKEW's absolute
level carries the interpretable regime signal, similar to VRP.
"""

try:
    skew = yf.download("^SKEW", start="1990-01-01", progress=False)
    if isinstance(skew.columns, pd.MultiIndex):
        skew.columns = skew.columns.droplevel(1)

    skew_w = skew["Close"].resample("W-FRI").last().rename("skew_index")
    print("SKEW Index preview:")
    print(skew_w.head())

    plt.figure(figsize=(12, 4))
    plt.plot(skew_w.index, skew_w)
    plt.axhline(130, color='orange', linestyle='--', alpha=0.5, label='130 — elevated tail risk')
    plt.axhline(140, color='red',    linestyle='--', alpha=0.5, label='140 — high tail risk')
    plt.title("CBOE SKEW Index — Quiet Tail-Risk Buildup (Weekly)")
    plt.ylabel("SKEW")
    plt.legend()
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"SKEW Index download failed: {e}")
    skew_w = pd.Series(dtype=float, name="skew_index")


# ============================================================
# NEW FEATURE 16: TIPS BREAKEVEN INFLATION (10-Year Inflation Expectation)
# ============================================================
"""
The 10-year TIPS breakeven rate is the market's forward-looking estimate
of average inflation over the next decade — the spread between nominal
Treasury yields and inflation-protected (TIPS) yields. It is the primary
signal for distinguishing the 2022 inflation-driven bear market from the
2008 financial crisis: in 2022, breakevens rose sharply as the Fed fell
behind the curve; in 2008 they collapsed as deflation fears dominated.

Without this signal, XGBoost has no basis for separating two episodes
that look similar in VIX, EGARCH, and breadth space but have fundamentally
different causes and optimal portfolio responses.

Source: FRED (T10YIE — 10-Year Breakeven Inflation Rate). Daily series,
resampled to weekly Friday frequency using the last observation and then
forward-filled to handle holiday gaps.
"""

try:
    tips = web.DataReader("T10YIE", "fred", start="2000-01-01")
    tips.columns = ["tips_breakeven"]
    tips_w = tips.resample("W-FRI").last().ffill()["tips_breakeven"]
    print("TIPS Breakeven preview:")
    print(tips_w.head())

    plt.figure(figsize=(12, 4))
    plt.plot(tips_w.index, tips_w)
    plt.title("10-Year TIPS Breakeven Inflation Rate (Weekly)")
    plt.ylabel("Breakeven (%)")
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"TIPS Breakeven download failed: {e}")
    tips_w = pd.Series(dtype=float, name="tips_breakeven")


# ============================================================
# NEW FEATURE 17: DXY DOLLAR INDEX (USD Strength)
# ============================================================
"""
The DXY index measures the U.S. dollar against a basket of six major
currencies (EUR, JPY, GBP, CAD, SEK, CHF). The dollar surged approximately
15% in 2022 as the Fed raised rates faster than other central banks — a
regime-specific signal orthogonal to equity volatility.

Two Sigma's regime research identified foreign currency as the
highest-returning factor cluster in their Inflation regime, making DXY
a natural complement to TIPS for identifying inflation-driven episodes.

Two columns:
  dxy_level  — log of weekly Friday close (captures trend and level)
  dxy_change — week-over-week percentage change (captures momentum)

Source: Yahoo Finance (DX-Y.NYB).
"""

try:
    dxy = yf.download("DX-Y.NYB", start="2000-01-01", progress=False)
    if isinstance(dxy.columns, pd.MultiIndex):
        dxy.columns = dxy.columns.droplevel(1)
    dxy_close = dxy["Close"].resample("W-FRI").last()
    dxy_df = pd.DataFrame(index=dxy_close.index)
    dxy_df["dxy_level"]  = np.log(dxy_close)
    dxy_df["dxy_change"] = dxy_close.pct_change()
    print("DXY Dollar Index preview:")
    print(dxy_df.head())

    plt.figure(figsize=(12, 4))
    plt.plot(dxy_df.index, dxy_df["dxy_level"])
    plt.title("DXY Dollar Index — Log Level (Weekly)")
    plt.ylabel("Log DXY")
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"DXY Dollar Index download failed: {e}")
    dxy_df = pd.DataFrame(columns=["dxy_level", "dxy_change"])


# ============================================================
# NEW FEATURE 18: SPY ROLLING RETURNS (1-Month and 3-Month)
# ============================================================
"""
Rolling returns over 1-month (4-week) and 3-month (13-week) horizons
capture the sustained price trend context in which other signals arrive.
A volatility spike in a market that has already fallen 10% over 3 months
is structurally different from the same spike in a flat or rising market.

HSBC ECCLES found rolling return features were their most important
feature class across all regime types, outperforming implied volatility
measures.

Two columns:
  spy_ret_1m — 4-week rolling log return
  spy_ret_3m — 13-week rolling log return

Derived from spy_w already computed above for Feature 14 (MACD).
"""

spy_log_ret = np.log(spy_w / spy_w.shift(1))
spy_ret_df = pd.DataFrame(index=spy_w.index)
spy_ret_df["spy_ret_1m"] = spy_log_ret.rolling(4).sum()
spy_ret_df["spy_ret_3m"] = spy_log_ret.rolling(13).sum()
print("SPY Rolling Returns preview:")
print(spy_ret_df.head(20))

plt.figure(figsize=(12, 4))
plt.plot(spy_ret_df.index, spy_ret_df["spy_ret_1m"], label="1-month", linewidth=0.8)
plt.plot(spy_ret_df.index, spy_ret_df["spy_ret_3m"], label="3-month", linewidth=0.8)
plt.axhline(0, color="black", linewidth=0.5)
plt.title("SPY Rolling Log Returns (Weekly)")
plt.ylabel("Log Return")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# NEW FEATURE 19: VVIX (Volatility of VIX)
# ============================================================
"""
The CBOE VVIX Index measures the implied volatility of VIX options —
the volatility of volatility. When VVIX rises, options on VIX are being
bid up, signaling that sophisticated participants expect VIX itself to
move sharply. VVIX often fires before VIX because it captures positioning
rather than realized fear.

Historically, VVIX has led VIX by days to weeks at the onset of stress
regimes, giving the model a forward-leaning early warning that complements
the contemporaneous nature of the VIX level signal.

We use the log level (not differenced) because the absolute level of
VVIX carries the regime signal, analogous to the treatment of VIX level.

Source: Yahoo Finance (^VVIX), available from around 2006.
"""

try:
    vvix = yf.download("^VVIX", start="2006-01-01", progress=False)
    if isinstance(vvix.columns, pd.MultiIndex):
        vvix.columns = vvix.columns.droplevel(1)
    vvix_w = np.log(vvix["Close"].resample("W-FRI").last()).rename("vvix_level")
    print("VVIX preview:")
    print(vvix_w.head())

    plt.figure(figsize=(12, 4))
    plt.plot(vvix_w.index, vvix_w)
    plt.title("VVIX — Volatility of VIX, Log Level (Weekly)")
    plt.ylabel("Log VVIX")
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"VVIX download failed: {e}")
    vvix_w = pd.Series(dtype=float, name="vvix_level")


# ============================================================
# NEW FEATURE 20: FAMA-FRENCH HML AND SMB (Style Rotation)
# ============================================================
"""
The Fama-French HML (value minus growth) and SMB (small minus big)
factors capture style rotation between equity market segments. Rotation
away from growth toward value, or from large-cap toward small-cap, is a
leading indicator of regime transitions — sophisticated investors
repositioning before a regime is visible in headline indices.

We sum daily returns to weekly (W-FRI), which preserves the directional
move without amplifying noise from log-compounding.

Two columns:
  ff_hml_w — weekly HML return (value factor)
  ff_smb_w — weekly SMB return (size factor)

Source: Fama-French daily factors from Kenneth French's data library —
the same source used for EGARCH in 01_features_original.py.
Returns divided by 100 to convert from percent to decimal.
"""

try:
    ff_url = (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french"
        "/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    )
    ff_raw = pd.read_csv(ff_url, skiprows=3)
    ff_raw = ff_raw.rename(columns={ff_raw.columns[0]: "Date"})
    ff_raw = ff_raw[ff_raw["Date"].astype(str).str.isnumeric()]
    ff_raw["Date"] = pd.to_datetime(ff_raw["Date"], format="%Y%m%d")
    ff_raw = ff_raw.set_index("Date")
    ff_raw = ff_raw.apply(pd.to_numeric, errors="coerce")

    ff_style = pd.DataFrame({
        "ff_hml_w": (ff_raw["HML"] / 100).resample("W-FRI").sum(),
        "ff_smb_w": (ff_raw["SMB"] / 100).resample("W-FRI").sum(),
    })
    print("FF HML / SMB weekly preview:")
    print(ff_style.head())

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].bar(ff_style.index, ff_style["ff_hml_w"],
                color=ff_style["ff_hml_w"].apply(lambda x: "#2ca25f" if x >= 0 else "#de2d26"),
                width=5)
    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].set_title("FF HML (Value Factor) — Weekly Return")
    axes[0].set_ylabel("Return")
    axes[1].bar(ff_style.index, ff_style["ff_smb_w"],
                color=ff_style["ff_smb_w"].apply(lambda x: "#2ca25f" if x >= 0 else "#de2d26"),
                width=5)
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].set_title("FF SMB (Size Factor) — Weekly Return")
    axes[1].set_ylabel("Return")
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"Fama-French HML/SMB download failed: {e}")
    ff_style = pd.DataFrame(columns=["ff_hml_w", "ff_smb_w"])


# ============================================================
# SAVE OUTPUTS
# ============================================================

with open("features_23_data/features_new.pkl", "wb") as f:
    pickle.dump({
        "pcr_w":          pcr_w,          # Put/Call ratio (weekly)
        "rv_ratio":       rv_ratio,        # Realized vol ratio (weekly)
        "credit_stress":  credit_stress,   # TED or HYG/LQD (weekly)
        "breadth_weekly": breadth_weekly,  # % stocks above 200d MA (weekly)
        "macd_hist":      macd_hist,       # MACD histogram (weekly)
        "skew_w":         skew_w,          # SKEW index (weekly)
        "tips_w":         tips_w,          # TIPS breakeven inflation (weekly)
        "dxy_df":         dxy_df,          # DXY dollar index, level + change (weekly)
        "spy_ret_df":     spy_ret_df,      # SPY rolling returns 1m, 3m (weekly)
        "vvix_w":         vvix_w,          # VVIX log level (weekly)
        "ff_style":       ff_style,        # FF HML and SMB weekly returns
    }, f)

print("\nSaved: features_new.pkl")