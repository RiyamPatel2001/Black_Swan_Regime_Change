# -*- coding: utf-8 -*-
"""
01_features_original.py
=======================
Layer 1 (fast) and Layer 2 (slow) original features from Kexin's pipeline.

Produces and saves:
  features      — VIX-based signals (level, change, spike)
  egarch_weekly — EGARCH conditional volatility
  move_weekly   — MOVE bond implied volatility
  mpu           — Monetary Policy Uncertainty (monthly)
  mu            — Macroeconomic Uncertainty, 3 horizons (monthly)

Run this file first. All subsequent files load from features_original.pkl.

Dependencies:
  pip install arch yfinance pandas-datareader
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas_datareader.data as web
from arch import arch_model


# ============================================================
# FEATURE ZOO 1–3: VIX (Market-Implied Volatility)
# ============================================================
"""
VIX is the CBOE Volatility Index — the market's expectation of 30-day
forward volatility on the S&P 500, derived from option prices.

We construct three features:
  1. level  — log of the weekly closing VIX. Captures the overall risk
               environment; log-transforming compresses the fat right tail.
  2. change — week-over-week percentage change. Captures the direction and
               momentum of uncertainty (DELTA-VIX in the paper's notation).
  3. spike  — weekly high divided by weekly close. Measures intra-week panic
               spikes that revert by Friday but still signal elevated fear.

Source: Yahoo Finance (^VIX), resampled to Friday closes.
Paper finding: VIX carries a negative risk premium of -0.33% to -0.54%
per month — the single most robust priced factor across all model specs.
"""

vix = yf.download("^VIX", start="1990-01-01", interval="1d")

if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.droplevel(1)

vix_w = vix.resample("W-FRI").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last"
})

features = pd.DataFrame(index=vix_w.index)
features["level"]  = np.log(vix_w["Close"])           # 1. Risk environment (log scale)
features["change"] = vix_w["Close"].pct_change()       # 2. Direction and momentum of risk
features["spike"]  = vix_w["High"] / vix_w["Close"]   # 3. Intra-week tail risk

features = features.dropna()
print("VIX features preview:")
print(features.head())

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
axes[0].plot(features.index, features["level"])
axes[0].set_title("VIX Level (log Close)")
axes[0].set_ylabel("Level")
axes[1].plot(features.index, features["change"])
axes[1].set_title("VIX Change (pct)")
axes[1].set_ylabel("Change")
axes[2].plot(features.index, features["spike"])
axes[2].set_title("VIX Spike (High / Close)")
axes[2].set_ylabel("Spike")
plt.tight_layout()
plt.show()


# ============================================================
# FEATURE ZOO 4: EGARCH (Short-Run Conditional Volatility)
# ============================================================
"""
EGARCH(1,1) is an asymmetric volatility model estimated on daily market
returns. Unlike VIX (which looks 30 days forward using options), EGARCH
captures the 1-day conditional variance and responds within the same
trading session to a large negative return.

The key property is the leverage effect: negative return shocks raise
future volatility more than positive shocks of equal magnitude. This
asymmetry is critical for stress regime detection because crashes, not
rallies, drive regime transitions.

Data source: Fama-French daily market factor (Mkt-RF + RF) from Kenneth
French's data library, used as a proxy for the CRSP value-weighted index
(which requires WRDS access). Aggregated to weekly frequency by averaging
daily conditional volatility estimates within each week.

Paper finding: EGARCH carries a significant negative premium on size/value
portfolios and tends to lead VIX at the very onset of a volatility spike.
"""

url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
ff = pd.read_csv(url, skiprows=3)
ff = ff.rename(columns={ff.columns[0]: "Date"})
ff = ff[ff["Date"].astype(str).str.isnumeric()]
ff["Date"] = pd.to_datetime(ff["Date"], format="%Y%m%d")
ff = ff.set_index("Date")
ff["market_ret"] = (ff["Mkt-RF"] + ff["RF"]) / 100

returns = ff["market_ret"].dropna()
model = arch_model(returns * 100, vol="EGARCH", p=1, q=1)
res = model.fit(disp="off")
egarch_vol = res.conditional_volatility
egarch_weekly = egarch_vol.resample("W-FRI").mean()

plt.figure(figsize=(12, 5))
plt.plot(egarch_weekly.index, egarch_weekly)
plt.title("EGARCH Conditional Volatility (Weekly)")
plt.xlabel("Date")
plt.ylabel("Volatility (%)")
plt.grid(True)
plt.show()


# ============================================================
# FEATURE ZOO 5: MPU (Monetary Policy Uncertainty)
# ============================================================
"""
The Monetary Policy Uncertainty index (Baker, Bloom & Davis 2016) is
constructed from the frequency of newspaper articles jointly referencing
the economy, uncertainty, and monetary policy keywords. It captures
time-varying uncertainty around Federal Reserve decisions.

Source: FRED (series: EPUMONETARY), monthly frequency.
We forward-fill to weekly so it aligns with the other features.
Forward-filling is appropriate because the index only changes when a
new monthly reading is released.
"""

mpu = web.DataReader("EPUMONETARY", "fred", start="1985-01-01")
print("MPU preview:")
print(mpu.head())

plt.figure(figsize=(12, 4))
plt.plot(mpu.index, mpu["EPUMONETARY"])
plt.title("Monetary Policy Uncertainty (MPU)")
plt.grid(True)
plt.show()


# ============================================================
# FEATURE ZOO 6–8: MU (Macroeconomic Uncertainty, JLN)
# ============================================================
"""
The Macroeconomic Uncertainty index (Jurado, Ludvigson & Ng 2015) measures
the conditional volatility of forecast errors across a large panel of
macroeconomic variables. It captures how difficult it is to predict the
economy at three horizons:
  - MU_1M  → short-term macro uncertainty
  - MU_3M  → medium-term macro uncertainty
  - MU_12M → long-term structural uncertainty

Source: FRED (JLNUM1M, JLNUM3M, JLNUM12M), monthly frequency.
Forward-filled to weekly for alignment with other features.
"""

start = "1960-01-01"
mu_1m  = web.DataReader("JLNUM1M",  "fred", start)
mu_3m  = web.DataReader("JLNUM3M",  "fred", start)
mu_12m = web.DataReader("JLNUM12M", "fred", start)
mu = pd.concat([mu_1m, mu_3m, mu_12m], axis=1)
mu.columns = ["MU_1M", "MU_3M", "MU_12M"]
print("MU preview:")
print(mu.head())

plt.figure(figsize=(14, 6))
plt.plot(mu.index, mu["MU_1M"],  label="MU 1M")
plt.plot(mu.index, mu["MU_3M"],  label="MU 3M")
plt.plot(mu.index, mu["MU_12M"], label="MU 12M")
plt.legend()
plt.title("Macroeconomic Uncertainty (JLN)")
plt.grid(True)
plt.show()


# ============================================================
# NOTE: VRP (Variance Risk Premium) — Unavailable
# ============================================================
"""
VRP is defined as implied variance (VIX^2) minus realized variance
(Oxford-Man Institute Realized Library). The Oxford-Man library was
discontinued in 2022, making this signal unavailable for live updates.
It remains in the framework design for completeness but is excluded
from this implementation.
"""


# ============================================================
# FEATURE ZOO 9: MOVE (Bond Market Volatility)
# ============================================================
"""
The ICE BofA MOVE Index measures the implied volatility of U.S. Treasury
options across 2-, 5-, 10-, and 30-year maturities. It is the fixed income
analogue of VIX — often called 'the VIX for bonds.'

MOVE and VIX are not redundant. A MOVE spike without a VIX spike (e.g.,
Fed policy surprises) can be an early warning of equity regime deterioration
because rate uncertainty drives discount rate uncertainty and equity
valuations. The paper finds MOVE is the only additional uncertainty factor
that carries a statistically significant pricing impact after controlling
for VIX and EGARCH.

Source: Yahoo Finance (^MOVE), available reliably from 2000 onward.
"""

move = yf.download("^MOVE", start="2000-01-01")
if isinstance(move.columns, pd.MultiIndex):
    move.columns = move.columns.droplevel(1)

move_w = move.resample("W-FRI").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last"
})
move_weekly = move_w["Close"]
print("MOVE preview:")
print(move_weekly.head())

plt.figure(figsize=(12, 5))
plt.plot(move_weekly.index, move_weekly)
plt.title("MOVE Index — Bond Implied Volatility (Weekly)")
plt.xlabel("Date")
plt.ylabel("MOVE")
plt.grid(True)
plt.show()


# ============================================================
# SAVE OUTPUTS
# ============================================================

import pickle

with open("features_data/features_original.pkl", "wb") as f:
    pickle.dump({
        "features":      features,       # VIX level, change, spike
        "egarch_weekly": egarch_weekly,  # EGARCH conditional vol
        "move_weekly":   move_weekly,    # MOVE bond vol
        "mpu":           mpu,            # Monetary policy uncertainty (monthly)
        "mu":            mu,             # Macro uncertainty (monthly)
    }, f)

print("\nSaved: features_original.pkl")
print(f"VIX features shape:   {features.shape}")
print(f"EGARCH weekly shape:  {egarch_weekly.shape}")
print(f"MOVE weekly shape:    {move_weekly.shape}")
print(f"MPU shape:            {mpu.shape}")
print(f"MU shape:             {mu.shape}")