# -*- coding: utf-8 -*-
"""
03_merge_and_diagnostics.py
===========================
Loads all original and new features, merges them into a single
weekly-aligned dataframe, standardizes, and runs diagnostics.

Requires: features_original.pkl  (from 01_features_original.py)
          features_new.pkl        (from 02_features_new.py)
Produces: features_23_data/df_merged.pkl  (used by 04 and 05)

New signals added (features 16-20 + macro signals)
---------------------------------------------------
  TIPS breakeven (T10YIE) and DXY dollar index specifically address the
  2022 bear market miss: the 2022 episode was inflation-driven (breakevens
  rose, dollar surged), whereas 2008 was credit-driven (opposite pattern).
  These two signals give the model the structural differentiation it
  previously lacked for separating inflation from financial-crisis regimes.

  Additional signals: SPY rolling returns (trend context per HSBC ECCLES),
  Fama-French HML/SMB (style rotation), INDPRO MoM (real activity),
  CPI YoY (realized inflation), BBB OAS (fast credit stress channel).

  VVIX is excluded: only available from 2007, would lose ~260 weeks of
  pre-GFC history. Re-include if historical data becomes available.

Known data issues handled here
-------------------------------
  1. pcr_w (Put/Call ratio) — CBOE URL returns 403, data only covers
     1995-2004. Excluded unless download succeeds for the full period.

  2. credit_stress (TED spread) — FRED discontinued TEDRATE in 2023.
     Series ends 2022-01-21. Two merge options offered (see below).

  3. EGARCH — one NaN at 1933-03-10 (before our sample, harmless).
     Dropped by dropna() on the merged frame.

  4. MOVE — one NaN at 2013-03-22. Filled by forward-fill before merge.

  5. skew_w — one NaN at 2000-09-29. Filled by forward-fill before merge.

  6. rv_ratio — first 25 NaNs (warm-up for the 26-week window).
     Dropped by dropna() on the merged frame.

  7. spy_ret_df — 13-week warmup NaNs from the 3-month rolling window.
     Dropped by dropna() on the merged frame.

Merge options
-------------
  OPTION A — Full feature set (up to 25 features), window to 2022-01-21
    Includes: ted_spread + delta_ted
  OPTION B — Feature set without TED (up to 23 features), window to 2025
    Excludes: ted_spread, delta_ted (TED discontinued)

Set MERGE_OPTION = "A" or "B" below.

Dependencies:
  pip install seaborn scikit-learn pandas-datareader
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import pandas_datareader.data as web
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

MERGE_OPTION = "B"   # "A" = full features to 2022 | "B" = 23 features to 2025


# ============================================================
# LOAD ALL FEATURES
# ============================================================

with open("features_data/features_original.pkl", "rb") as f:
    orig = pickle.load(f)

with open("features_23_data/features_new.pkl", "rb") as f:
    new = pickle.load(f)

features       = orig["features"]        # level, change, spike
egarch_weekly  = orig["egarch_weekly"]
move_weekly    = orig["move_weekly"]
mpu            = orig["mpu"]
mu             = orig["mu"]

pcr_w          = new["pcr_w"]            # may be incomplete if CBOE URL failed
rv_ratio       = new["rv_ratio"]
credit_stress  = new["credit_stress"]    # ends 2022-01-21 (TED discontinued)
breadth_weekly = new["breadth_weekly"]
macd_hist      = new["macd_hist"]
skew_w         = new["skew_w"]

# New signals (features 16-20) — each may be empty if the download failed
tips_w         = new["tips_w"]           # TIPS breakeven inflation (weekly)
dxy_df         = new["dxy_df"]           # DXY dollar index: dxy_level, dxy_change
spy_ret_df     = new["spy_ret_df"]       # SPY rolling returns: spy_ret_1m, spy_ret_3m
vvix_w         = new["vvix_w"]           # VVIX log level (weekly, from ~2006)
ff_style       = new["ff_style"]         # FF HML and SMB: ff_hml_w, ff_smb_w


# ============================================================
# KEXIN'S MACRO SIGNALS — Download and Prepare
# ============================================================
# INDPRO, CPI, and BBB OAS were part of the original Kexin pipeline
# but were never added to base_pieces. TIPS + DXY address the 2022 miss
# at the market-expectation level; these macro signals add slower-moving
# but structurally important real-economy and credit context.
#
# All three are monthly or daily FRED series forward-filled to weekly
# Friday frequency so they align with the rest of the feature matrix.

try:
    indpro = web.DataReader("INDPRO", "fred", start="1990-01-01")
    indpro_mom = indpro["INDPRO"].pct_change()
    indpro_w = indpro_mom.resample("W-FRI").ffill().rename("indpro_mom")
    print(f"INDPRO loaded: {indpro_w.dropna().index[0].date()} "
          f"to {indpro_w.index[-1].date()}")
except Exception as e:
    print(f"INDPRO download failed: {e}")
    indpro_w = pd.Series(dtype=float, name="indpro_mom")

try:
    cpi = web.DataReader("CPIAUCSL", "fred", start="1990-01-01")
    cpi_yoy = cpi["CPIAUCSL"].pct_change(12)
    cpi_w = cpi_yoy.resample("W-FRI").ffill().rename("cpi_yoy")
    print(f"CPI loaded: {cpi_w.dropna().index[0].date()} "
          f"to {cpi_w.index[-1].date()}")
except Exception as e:
    print(f"CPI download failed: {e}")
    cpi_w = pd.Series(dtype=float, name="cpi_yoy")

try:
    bbb = web.DataReader("BAMLC0A4CBBB", "fred", start="1997-01-01")
    bbb.columns = ["bbb_oas"]
    bbb_w = bbb.resample("W-FRI").last().ffill()["bbb_oas"]
    print(f"BBB OAS loaded: {bbb_w.index[0].date()} to {bbb_w.index[-1].date()}")
except Exception as e:
    print(f"BBB OAS download failed: {e}")
    bbb_w = pd.Series(dtype=float, name="bbb_oas")


# ============================================================
# PRE-MERGE CLEANING
# ============================================================

# Forward-fill single isolated NaNs before merging so they do not
# silently drop entire weeks from the merged frame.
# Note: pandas 3.x dropped fillna(method=); use .ffill() directly.
move_weekly = move_weekly.ffill()   # 1 NaN at 2013-03-22
skew_w      = skew_w.ffill()        # 1 NaN at 2000-09-29

# DXY may have isolated holiday NaNs — fill before merge.
if isinstance(dxy_df, pd.DataFrame) and not dxy_df.empty:
    dxy_df = dxy_df.ffill()

# Rename for clarity in the merged frame
egarch_w = egarch_weekly.rename("EGARCH")
move_w   = move_weekly.rename("MOVE")

# Resample monthly series to weekly Friday frequency by forward-filling
mu_w  = mu.resample("W-FRI").ffill()
mpu_w = mpu.resample("W-FRI").ffill()["EPUMONETARY"].rename("MPU")


# ============================================================
# MERGE
# ============================================================

base_pieces = [
    features,         # level, change, spike
    egarch_w,         # EGARCH
    move_w,           # MOVE
    mu_w,             # MU_1M, MU_3M, MU_12M
    mpu_w,            # MPU
    rv_ratio,         # rv_ratio
    macd_hist,        # macd_hist
    breadth_weekly,   # breadth_pct_above_200d
    skew_w,           # skew_index
]

# New signals from 02_features_new.py — include only if non-empty.
# An empty signal (failed download) would cause dropna() to remove all rows.
for sig in [tips_w, dxy_df, spy_ret_df, ff_style]:
    if isinstance(sig, (pd.DataFrame, pd.Series)) and not sig.empty:
        base_pieces.append(sig)
    else:
        name = (sig.name if isinstance(sig, pd.Series)
                else sig.columns.tolist() if hasattr(sig, "columns") else "unknown")
        print(f"  Skipping empty signal: {name} (download failed — re-run 02)")

# VVIX is only available from ~2007 onward. Including it would push the merged
# window start from 2002 to 2007, losing ~260 weeks of pre-GFC history.
# Include it only if it covers back to at least 2003 (full merge window coverage).
vvix_usable = (
    isinstance(vvix_w, pd.Series)
    and not vvix_w.empty
    and vvix_w.index[0] <= pd.Timestamp("2003-01-01")
)
if vvix_usable:
    print(f"VVIX included: {vvix_w.index[0].date()} to {vvix_w.index[-1].date()}")
    base_pieces.append(vvix_w)
else:
    start = vvix_w.index[0].date() if not vvix_w.empty else "N/A"
    print(f"VVIX excluded (starts {start} — would shorten merge window to ~2007).")

# Kexin's macro signals — include only if non-empty.
for sig in [indpro_w, cpi_w, bbb_w]:
    if isinstance(sig, pd.Series) and not sig.empty:
        base_pieces.append(sig)
    else:
        print(f"  Skipping empty macro signal: {getattr(sig, 'name', 'unknown')}")

# Include PCR only if it has full coverage (current CBOE URL succeeded).
# If pcr_w ends before 2010, it only covers the archive (1995-2004), which
# would cut the merged window to ~100 weeks — too short to be useful.
pcr_usable = (
    isinstance(pcr_w, (pd.DataFrame, pd.Series))
    and not pcr_w.empty
    and not pcr_w.attrs.get("incomplete", False)
    and pcr_w.index[-1].year >= 2015
)
if pcr_usable:
    print(f"PCR included: {pcr_w.index[0].date()} to {pcr_w.index[-1].date()}")
    base_pieces.append(pcr_w)
else:
    print("PCR excluded (coverage ends before 2015 — re-run 02 after fixing CBOE access).")

if MERGE_OPTION == "A":
    pieces = base_pieces + [credit_stress]
    option_label = "A (up to 25 features, 2002-2022)"
else:
    pieces = base_pieces
    option_label = "B (up to 23 features, 2002-2025)"

df = pd.concat(pieces, axis=1, sort=True)
df = df.dropna()

print(f"\nMerge option: {option_label}")
print(f"Shape:        {df.shape[0]} weeks  x  {df.shape[1]} features")
print(f"Date range:   {df.index[0].date()}  to  {df.index[-1].date()}")
print(f"\nColumns:")
for col in df.columns:
    print(f"  {col}")
print()
print(df.head())


# ============================================================
# STANDARDIZE
# ============================================================
"""
All features are standardized to zero mean and unit variance before
being passed to HMM and GMM. This is necessary because both models use
Gaussian emission distributions — features on different scales would
otherwise dominate the learned covariance structure.

The StandardScaler is fit on the full sample here. In a production or
walk-forward validation setting, fit it on a rolling or expanding window
to avoid look-ahead bias.
"""

scaler = StandardScaler()
X = scaler.fit_transform(df)

df_scaled = pd.DataFrame(X, index=df.index, columns=df.columns)

plt.figure(figsize=(14, 6))
for col in df_scaled.columns:
    plt.plot(df_scaled.index, df_scaled[col], alpha=0.6, label=col, linewidth=0.8)
plt.legend(ncol=4, fontsize=7)
plt.title(f"All Regime Features — Standardized (Weekly) — Option {MERGE_OPTION}")
plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# CORRELATION HEATMAP
# ============================================================
"""
Checks for redundancy between features before passing them to the HMM.
Highly correlated pairs (|r| > 0.8) are candidates for removal to
prevent noisy covariance estimation.

Expected relationships:
  - level (VIX) and EGARCH:           moderately positive (both measure vol)
  - skew_index and level:              weak to moderate positive
  - breadth_pct_above_200d and level:  negative (breadth falls as VIX rises)
  - ted_spread and MOVE (option A):    co-move during cross-market stress
"""

plt.figure(figsize=(13, 11))
sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7}
)
plt.title(f"Feature Correlation Heatmap — All Signals (Option {MERGE_OPTION})")
plt.tight_layout()
plt.show()


# ============================================================
# SAVE OUTPUTS
# ============================================================

with open("features_23_data/df_merged.pkl", "wb") as f:
    pickle.dump({
        "df":           df,
        "X":            X,
        "scaler":       scaler,
        "merge_option": MERGE_OPTION,
    }, f)

print(f"\nSaved: features_23_data/df_merged.pkl  (option {MERGE_OPTION})")
print(f"  df shape: {df.shape}")
print(f"  X shape:  {X.shape}")

if MERGE_OPTION == "A":
    print("\n  Note: Option A ends 2022-01-21 because TED spread was discontinued.")
    print("  Switch to MERGE_OPTION = 'B' to extend the window through 2025.")
else:
    print("\n  Note: Option B excludes TED spread (discontinued 2023).")
    print("  The HYG/LQD credit proxy can be added in 02_features_new.py")
    print("  to restore a credit stress signal with current coverage.")
