# %% [markdown]
# # Part 1: Demand forecasting for retail replenishment (M5 / Walmart)
# **Data:** M5 Forecasting (Kaggle): daily unit sales of 3,049 products in 10 Walmart stores across California,
# Texas and Wisconsin, Jan-2011 to May-2016, with prices, events and SNAP (US food-stamp) days.
#
# **Business question:** *how much should each store stock of each product, so we balance lost sales against
# excess inventory?* A forecast is only useful if it improves that decision, so this notebook builds the forecast
# and Part 2 (`m5_inventory`) turns it into stock levels and money.
#
# | Step | Question | Why it matters for the decision |
# |---|---|---|
# | 1 | What does demand look like? | 61% of item-days sell zero: standard methods assume smooth demand and break |
# | 2 | What drives demand? | Food-stamp days, prices and holidays change how much stock is needed and when |
# | 3 | Which forecasting method is best, and for which items? | Tested the way it would be used: train on the past, forecast the next 28 days |
# | 4 | How uncertain is each forecast? | Safety stock depends on the *range* of demand, not the average |
# | 5 | Do forecasts add up across store, department and item? | Store managers, buyers and planners need numbers that agree |
#
# **Modelling scope:** drivers and demand anatomy use all 10 stores; forecasting models one store per state
# (CA_1, TX_1, WI_1 = 9,147 item-store series) to fit in a laptop's memory. Everything else is identical for 10 stores.

# %%
import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import nbinom, poisson, norm
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT = os.environ.get("OUT_DIR", "results")
os.makedirs(f"{OUT}/cache", exist_ok=True)
SEED = 42
rng = np.random.RandomState(SEED)
R = {}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
BLUE, RED, GREY, GREEN, AMBER, PURPLE = "#1f5fa8", "#c0392b", "#8c8c8c", "#2e8b57", "#d68910", "#7d3c98"

cal = pd.read_csv(f"{DATA_DIR}/calendar.csv", parse_dates=["date"])
dcols = [f"d_{i}" for i in range(1, 1942)]
sales = pd.read_csv(f"{DATA_DIR}/sales_train_evaluation.csv", dtype={c: np.int16 for c in dcols})
prices = pd.read_csv(f"{DATA_DIR}/sell_prices.csv")
cal = cal.iloc[:1941].copy()
Y_all = sales[dcols].values.astype(np.float32)            # 30,490 series x 1,941 days
N_DAYS = Y_all.shape[1]
print(Y_all.shape)

# price matrix (series x days): weekly price mapped to days; NaN = item not on sale yet
wk = cal.wm_yr_wk.values
weeks = np.unique(wk)
wk_idx = np.searchsorted(weeks, wk)
pw = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
pw = pw.reindex(columns=weeks)
pw = pw.reindex(pd.MultiIndex.from_arrays([sales.store_id, sales.item_id])).values.astype(np.float32)
P_all = pw[:, wk_idx]
del pw

# %% [markdown]
# ## 0. Sales are not demand: finding the stock-outs
# **Why:** M5 records *sales*. When a shelf is empty, sales are zero even though shoppers wanted the item. Treating those
# zeros as "no demand" teaches the model to under-forecast, makes products look more irregular than they are, and hides
# the cost of running out. So before anything else we separate true zero-demand days from likely stock-outs.
#
# **Method:** for every run of consecutive zero-sale days while the item was on sale, ask: *if the item kept selling the
# way it did over the 8 weeks before the run, how likely is a gap this long?* Volatile items have zero days more often
# than steady ones with the same average, so we use a **negative binomial** fitted to each item's own mean and variance
# in those 8 weeks: chance of one zero day = (k / (k + rate))^k, and of a run of d zero days = that to the power d.
# If it is below 1 in 1,000, we flag the run as a **likely stock-out** and estimate the missed demand as the pre-run rate.
# Example: a steady item selling 2 a day with 4 straight zero days (≈ e^−8 ≈ 0.0003) is flagged; an item selling
# 0.2 a day with 4 zero days (≈ 0.45) is not; a very volatile item averaging 10 a day can have a single zero day by chance.
#
# Runs longer than 4 weeks are treated differently: a store normally refills a shelf within weeks, so a month-plus gap
# is more likely a delisting or discontinued item. Those days are also excluded from training and scoring, but we do
# **not** count them as lost demand.
#
# Caveat: a genuine collapse in demand (end of season, a competitor's promotion) can also produce long zero runs, so
# these are *likely* stock-outs, and the lost-demand figure is an estimate.

# %%
ONSALE_all = np.isfinite(P_all)
def flag_stockouts(Ys, onsale, thr=1e-3, win=56, min_obs=14, max_run=28):
    n, T = Ys.shape
    z = (Ys == 0) & onsale
    cf = np.zeros((n, T), np.int32); cb = np.zeros((n, T), np.int32)
    for t in range(T):
        cf[:, t] = (cf[:, t - 1] + 1) * z[:, t] if t else z[:, t]
    for t in range(T - 1, -1, -1):
        cb[:, t] = (cb[:, t + 1] + 1) * z[:, t] if t < T - 1 else z[:, t]
    runlen = np.where(z, cf + cb - 1, 0)
    start = np.clip(np.arange(T)[None, :] - cf + 1, 0, T - 1)            # first day of the run each zero belongs to
    del cf, cb
    yo = np.where(onsale, Ys, 0).astype(np.float64)
    def window_sum(a):
        C = np.zeros((n, T + 1)); C[:, 1:] = np.cumsum(a, axis=1)
        return np.take_along_axis(C, start, 1) - np.take_along_axis(C, np.clip(start - win, 0, None), 1)
    s_n, s1, s2 = window_sum(onsale.astype(np.float64)), window_sum(yo), window_sum(yo ** 2)
    on_n = np.maximum(onsale.sum(1), 1)
    m_all = yo.sum(1) / on_n; v_all = (yo ** 2).sum(1) / on_n - m_all ** 2
    enough = s_n >= min_obs
    rate = np.where(enough, s1 / np.maximum(s_n, 1), m_all[:, None])
    var = np.where(enough, s2 / np.maximum(s_n, 1) - rate ** 2, v_all[:, None])
    # negative binomial chance of a zero day, allowing for each item's own day-to-day volatility
    k = np.where(var > rate * 1.01, rate ** 2 / np.maximum(var - rate, 1e-9), 1e4)
    k = np.clip(k, 0.05, 1e4)
    p0 = np.where(rate > 0, (k / (k + rate)) ** k, 1.0)
    flag = z & (p0 ** runlen < thr)
    short = flag & (runlen <= max_run)                  # likely stock-out: shelves are normally refilled within weeks
    return flag, np.where(short, rate, 0).astype(np.float32)

FLAG_all = np.zeros(Y_all.shape, bool); MISS_all = np.zeros(Y_all.shape, np.float32)
for c0 in range(0, len(Y_all), 4000):                  # in chunks, to keep memory low
    FLAG_all[c0:c0 + 4000], MISS_all[c0:c0 + 4000] = flag_stockouts(Y_all[c0:c0 + 4000], ONSALE_all[c0:c0 + 4000])
Yc_all = np.where(FLAG_all, MISS_all, Y_all).astype(np.float32)        # sales with stock-out days filled by expected demand
L2 = slice(N_DAYS - 730, N_DAYS)
z2 = (Y_all[:, L2] == 0) & ONSALE_all[:, L2]
fl2 = FLAG_all[:, L2]
price_fill = np.nan_to_num(P_all[:, L2])
lost_units = MISS_all[:, L2].sum(1); sold_units = Y_all[:, L2].sum(1)
lost_rev = (MISS_all[:, L2] * price_fill).sum(1); sold_rev = (Y_all[:, L2] * price_fill).sum(1)
so_cat = pd.DataFrame({"cat": sales.cat_id, "state": sales.state_id, "lost_u": lost_units, "sold_u": sold_units,
                       "lost_r": lost_rev, "sold_r": sold_rev, "days": fl2.sum(1)})
by_cat = so_cat.groupby("cat")[["lost_r", "sold_r"]].sum(); by_cat["share"] = by_cat.lost_r / (by_cat.lost_r + by_cat.sold_r)
by_state = so_cat.groupby("state")[["lost_r", "sold_r"]].sum(); by_state["share"] = by_state.lost_r / (by_state.lost_r + by_state.sold_r)
run_lengths = []
for i in rng.choice(len(Y_all), 3000, replace=False):          # sample of runs for the typical length
    f_ = (fl2[i] & (MISS_all[i, L2] > 0)).astype(int); d_ = np.diff(np.r_[0, f_, 0])
    run_lengths += list(np.where(d_ == -1)[0] - np.where(d_ == 1)[0])
R["stockouts"] = {
    "zero_share_raw": float((Y_all[:, L2] == 0).mean()),
    "not_on_sale_share": float(1 - ONSALE_all[:, L2].mean()),
    "share_of_zero_days_flagged": float(fl2.sum() / z2.sum()),
    "share_of_zero_days_stockout_short": float((fl2 & (MISS_all[:, L2] > 0)).sum() / z2.sum()),
    "share_of_zero_days_inactive_long": float((fl2 & (MISS_all[:, L2] == 0)).sum() / z2.sum()),
    "series_with_any_stockout": float(fl2.any(1).mean()),
    "true_zero_demand_share": float((z2 & ~fl2).sum() / (ONSALE_all[:, L2] & ~fl2).sum()),
    "item_days_flagged_share": float(fl2.sum() / ONSALE_all[:, L2].sum()),
    "median_run_days": float(np.median(run_lengths)) if run_lengths else None,
    "lost_units_2y": float(lost_units.sum()), "lost_revenue_2y": float(lost_rev.sum()),
    "lost_share_of_demand_revenue": float(lost_rev.sum() / (lost_rev.sum() + sold_rev.sum())),
    "lost_share_of_demand_units": float(lost_units.sum() / (lost_units.sum() + sold_units.sum())),
    "by_category": by_cat.share.round(4).to_dict(), "by_state": by_state.share.round(4).to_dict(),
}
print(R["stockouts"])

# example series with a flagged run, for the chart
cand = np.where(((fl2 & (MISS_all[:, L2] > 0))[:, -240:].sum(1) >= 8) & (Y_all[:, L2].mean(1) > 3))[0]
ex = cand[0] if len(cand) else int(np.argmax(fl2.sum(1)))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
yy = Y_all[ex, L2][-240:]; ff = fl2[ex][-240:]; mm = MISS_all[ex, L2][-240:]
ax[0].bar(np.arange(240), yy, color=BLUE, width=1, label="Recorded sales")
ax[0].bar(np.arange(240)[ff & (mm > 0)], mm[ff & (mm > 0)], color=RED, alpha=0.6, width=1, label="Likely stock-out: estimated missed demand")
ax[0].set(xlabel="Day (last 240 days)", ylabel="Units", title=f"Example: {sales.item_id[ex]} in {sales.store_id[ex]}")
ax[0].legend(frameon=False, fontsize=8)
lab = ["Foods", "Household", "Hobbies"]
vals = [by_cat.share.get(c, 0) * 100 for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]]
ax[1].bar(lab, vals, color=[GREEN, BLUE, AMBER])
for i, v_ in enumerate(vals):
    ax[1].text(i, v_ + 0.1, f"{v_:.1f}%", ha="center", fontsize=9)
ax[1].set(ylabel="% of estimated demand (revenue) lost", title="Demand lost to likely stock-outs (2 years)")
plt.tight_layout(); plt.savefig(f"{OUT}/00_stockouts.png"); plt.close()

# %% [markdown]
# ## 1. What does demand look like?
# **Why:** the right forecasting and stocking method depends on the *shape* of demand. Using only days the item was on
# sale and *not* in a likely stock-out (section 0), we apply the Syntetos-Boylan
# classification, standard in supply-chain practice:
# * **ADI** (average demand interval) = average number of days between sales.
# * **CV²** = how much the size of each sale varies (squared coefficient of variation of non-zero sales).
# * **Smooth** (sells most days, steady sizes), **Erratic** (most days, sizes vary), **Intermittent** (rare sales,
#   steady sizes), **Lumpy** (rare and varying: the hardest, and the typical shape of spare-parts demand).

# %%
LAST2Y = slice(N_DAYS - 730, N_DAYS)
v = Y_all[:, LAST2Y]
valid = ONSALE_all[:, LAST2Y] & ~FLAG_all[:, LAST2Y]          # clean days: on sale, not a likely stock-out
nz = (v > 0) & valid
n_nz = nz.sum(1)
adi = np.where(n_nz > 0, valid.sum(1) / np.maximum(n_nz, 1), np.inf)
mean_nz = np.where(n_nz > 0, (v * nz).sum(1) / np.maximum(n_nz, 1), np.nan)
var_nz = np.where(n_nz > 1, ((v - mean_nz[:, None]) ** 2 * nz).sum(1) / np.maximum(n_nz - 1, 1), np.nan)
cv2 = var_nz / mean_nz ** 2
cls = np.select([(adi < 1.32) & (cv2 < 0.49), (adi < 1.32), (cv2 < 0.49), n_nz > 1],
                ["Smooth", "Erratic", "Intermittent", "Lumpy"], "Too sparse")
units = v.sum(1)
sales["demand_class"] = cls
anat = pd.DataFrame({"cls": cls, "units": units, "dollars": (v * np.nan_to_num(P_all[:, LAST2Y])).sum(1)}).groupby("cls").agg(
    series=("units", "size"), units=("units", "sum"), dollars=("dollars", "sum"))
anat["share_series"] = anat.series / anat.series.sum()
anat["share_units"] = anat.units / anat.units.sum()
anat["share_dollars"] = anat.dollars / anat.dollars.sum()
srt = np.sort(units)[::-1]
R["anatomy"] = {"series": int(len(v)), "zero_share_last2y": float((v == 0).mean()),
                "zero_share_clean_days": float(1 - nz.sum() / valid.sum()),
                "top20pct_items_unit_share": float(srt[: len(srt) // 5].sum() / srt.sum()),
                "classes": anat.round(4).reset_index().to_dict(orient="records")}
print(anat.round(3))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
order = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Too sparse"]
a2 = anat.reindex([o for o in order if o in anat.index])
xx = np.arange(len(a2))
ax[0].bar(xx - 0.27, a2.share_series * 100, 0.27, color=GREY, label="% of products")
ax[0].bar(xx, a2.share_units * 100, 0.27, color=BLUE, label="% of units")
ax[0].bar(xx + 0.27, a2.share_dollars * 100, 0.27, color=GREEN, label="% of revenue")
ax[0].set_xticks(xx, a2.index, fontsize=8); ax[0].legend(frameon=False, fontsize=7)
ax[0].set(title="Demand types (clean days, last 2 years)", ylabel="%")
ax[1].plot(np.arange(1, len(srt) + 1) / len(srt) * 100, np.cumsum(srt) / srt.sum() * 100, color=BLUE, lw=2)
ax[1].axvline(20, color=GREY, ls="--", lw=0.8)
ax[1].text(22, 40, f"Top 20% of item-stores\n= {R['anatomy']['top20pct_items_unit_share']:.0%} of units", fontsize=8)
ax[1].set(xlabel="% of item-store series (best sellers first)", ylabel="% of units", title="Sales are concentrated")
dow = pd.DataFrame({"wd": cal.weekday.values[LAST2Y], "u": v.sum(0)}).groupby("wd").u.mean()
dow = dow.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
ax[2].bar([d_[:3] for d_ in dow.index], dow / dow.mean() * 100, color=AMBER)
ax[2].axhline(100, color="black", lw=0.8, ls="--")
ax[2].set(title="Weekly rhythm (index, 100 = average day)")
plt.tight_layout(); plt.savefig(f"{OUT}/01_demand_anatomy.png"); plt.close()

# %% [markdown]
# ## 2. What drives demand?
# **Why:** a forecast that knows *why* demand moves is more trustworthy, and the drivers are levers in their own
# right (pricing, promotions, staffing on SNAP days).
#
# **2a. SNAP days.** SNAP is US food assistance; each state pays it out on fixed days of the month. Regression on
# daily state x category totals: `log(units) = b × SNAP day + weekday + month-of-year x year + holiday effects`.
# Uplift = e^b − 1.

# %%
state = sales.state_id.values; catg = sales.cat_id.values
ev = cal.event_type_1.fillna("none").values
snap_rows = []
ev_cats = ["none"] + sorted(set(ev) - {"none"})
D = pd.get_dummies(pd.DataFrame({"wd": cal.weekday, "ym": cal.date.dt.to_period("M").astype(str),
                                 "ev": pd.Categorical(ev, categories=ev_cats)}), drop_first=True, dtype=float)
names_base = list(D.columns)
for st in ["CA", "TX", "WI"]:
    for cg in ["FOODS", "HOUSEHOLD", "HOBBIES"]:
        y = Y_all[(state == st) & (catg == cg)].sum(0)
        ok = y > 0                                      # Christmas: stores closed
        X = np.column_stack([np.ones(N_DAYS), cal[f"snap_{st}"].values, D.values])[ok]
        b, *_ = np.linalg.lstsq(X, np.log(y[ok]), rcond=None)
        e = np.log(y[ok]) - X @ b
        se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * (e @ e) / (len(e) - X.shape[1]))
        evb = {n.replace("ev_", ""): float(np.exp(b[2 + i]) - 1) for i, n in enumerate(names_base) if n.startswith("ev_")}
        snap_rows.append({"state": st, "category": cg, "uplift": float(np.exp(b[1]) - 1),
                          "ci_low": float(np.exp(b[1] - 1.96 * se[1]) - 1), "ci_high": float(np.exp(b[1] + 1.96 * se[1]) - 1),
                          **{f"event_{k}": v_ for k, v_ in evb.items()}})
snap = pd.DataFrame(snap_rows)
snap.to_csv(f"{OUT}/snap_uplift.csv", index=False)
R["snap"] = snap.round(4).to_dict(orient="records")
print(snap[["state", "category", "uplift", "ci_low", "ci_high"]].round(3))

# %% [markdown]
# **2b. Price changes.** How much do unit sales move when a price changes? Two simpler approaches gave *positive*
# "elasticities" (higher price, more sales), which is a red flag, not a finding: Walmart raises prices on items whose
# demand is growing, and M5 prices are weekly averages. So we use an **event study with a control group**:
# * an *event* = an item-store's weekly price moves by 10% or more (a cut or a rise), after 4 weeks at a stable price;
# * **lift** = change in log(1 + weekly units) from the 4 weeks before to the event week, **minus** the same change for all
#   other items in the same store that week (this removes seasons, holidays, SNAP and store-wide swings);
# * implied **elasticity** = lift ÷ change in log price. Uncertainty: bootstrap over events.
# Caveat: still observational (Walmart chooses when to cut), so read it as "what typically happens", not a law.

# %%
W0 = int(np.searchsorted(weeks, wk[N_DAYS - 3 * 364]))
n_w = len(weeks)
Yw = np.full((Y_all.shape[0], n_w), np.nan, np.float32)
Pw = np.full((Y_all.shape[0], n_w), np.nan, np.float32)
for j in range(n_w):
    m = wk_idx == j
    if m.sum() == 7:
        Yw[:, j] = Y_all[:, m].sum(1)
    Pw[:, j] = P_all[:, np.argmax(m)]
Yw, Pw = Yw[:, W0:], Pw[:, W0:]
ly, lp = np.log1p(Yw), np.log(Pw)
store_codes = pd.factorize(sales.store_id.values)[0]
pre = np.full(ly.shape, np.nan, np.float32)
for t in range(4, ly.shape[1]):
    pre[:, t] = ly[:, t - 4:t].mean(1)
chg = ly - pre
ctrl = np.full(chg.shape, np.nan, np.float32)
for s_ in np.unique(store_codes):              # store-week average change of all items (control)
    m = store_codes == s_
    ctrl[m] = np.nanmean(chg[m], 0, keepdims=True)
stable = np.full(lp.shape, False)
for t in range(5, lp.shape[1]):
    stable[:, t] = (np.nanmax(lp[:, t - 5:t], 1) - np.nanmin(lp[:, t - 5:t], 1)) < 0.01
dlp = lp - np.concatenate([np.full((lp.shape[0], 1), np.nan), lp[:, :-1]], axis=1)
active = np.nanmean(Yw, 1) >= 1                 # at least ~1 unit a week on average
ev_rows = []
for kind, mask in [("Price cut ≥10%", dlp <= np.log(0.9)), ("Price rise ≥10%", dlp >= np.log(1.1))]:
    for cg in ["FOODS", "HOUSEHOLD", "HOBBIES", "ALL"]:
        rows_ok = active & ((catg == cg) if cg != "ALL" else True)
        m = mask & stable & rows_ok[:, None] & np.isfinite(chg) & np.isfinite(ctrl)
        lift = (chg - ctrl)[m]; dp_ = dlp[m]
        if len(lift) < 30:
            continue
        bs = [np.mean(lift[i_]) for i_ in (rng.randint(0, len(lift), len(lift)) for _ in range(500))]
        el = lift.mean() / dp_.mean()
        ev_rows.append({"event": kind, "category": cg, "events": int(len(lift)), "avg_price_change": float(np.exp(dp_.mean()) - 1),
                        "lift": float(np.exp(lift.mean()) - 1), "lift_ci_low": float(np.exp(np.percentile(bs, 2.5)) - 1),
                        "lift_ci_high": float(np.exp(np.percentile(bs, 97.5)) - 1), "implied_elasticity": float(el)})
elas = pd.DataFrame(ev_rows)
elas.to_csv(f"{OUT}/price_change_events.csv", index=False)
R["price_events"] = elas.round(4).to_dict(orient="records")
print(elas.round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for i, cg in enumerate(["FOODS", "HOUSEHOLD", "HOBBIES"]):
    s_ = snap[snap.category == cg]
    ax[0].errorbar(np.arange(3) + (i - 1) * 0.22, s_.uplift * 100, yerr=[(s_.uplift - s_.ci_low) * 100, (s_.ci_high - s_.uplift) * 100],
                   fmt="o", color=[GREEN, BLUE, AMBER][i], label=cg.title(), capsize=2)
ax[0].set_xticks(range(3), ["CA", "TX", "WI"]); ax[0].axhline(0, color="black", lw=0.6)
ax[0].set(ylabel="Sales uplift on SNAP days (%)", title="Food-stamp days lift food sales"); ax[0].legend(frameon=False, fontsize=7)
e_ = elas[elas.category != "ALL"]
for i, (kind, c_) in enumerate([("Price cut ≥10%", GREEN), ("Price rise ≥10%", RED)]):
    k_ = e_[e_.event == kind].set_index("category").reindex(["FOODS", "HOUSEHOLD", "HOBBIES"])
    xx_ = np.arange(3) + (i - 0.5) * 0.36
    ax[1].bar(xx_, k_.lift * 100, 0.36, color=c_, label=kind,
              yerr=[(k_.lift - k_.lift_ci_low) * 100, (k_.lift_ci_high - k_.lift) * 100], capsize=2)
ax[1].set_xticks(range(3), ["Foods", "Household", "Hobbies"]); ax[1].axhline(0, color="black", lw=0.6)
ax[1].set(ylabel="Change in weekly units vs control (%)", title="Cuts lift sales; rises are confounded")
ax[1].legend(frameon=False, fontsize=7)
evc = [c for c in snap.columns if c.startswith("event_")]
evm = snap[evc].mean().rename(lambda c: c.replace("event_", "")).sort_values()
ax[2].barh(evm.index, evm.values * 100, color=PURPLE)
ax[2].axvline(0, color="black", lw=0.6)
ax[2].set(xlabel="Effect on daily sales (%)", title="Event days (avg across states/categories)")
plt.tight_layout(); plt.savefig(f"{OUT}/02_demand_drivers.png"); plt.close()

# %% [markdown]
# ## 3. Forecasting: which method, for which products?
# **Why:** stores reorder every few days for the next few weeks, so we forecast the next **28 days** (as in the
# M5 competition) and test like a real deployment: **rolling-origin backtest** with 3 consecutive 28-day windows
# at the end of the data. Each model only sees data before the window it forecasts.
#
# **Methods, from simple to advanced**
# * **Seasonal naive:** repeat the last observed week. The benchmark every method must beat.
# * **28-day moving average.**
# * **Croston (SBA) and TSB:** classic methods for intermittent demand. They forecast *how often* and *how much*
#   separately. TSB also lets the forecast decay when an item stops selling.
# * **Global gradient boosting:** one model for all 9,147 series, Poisson loss (suits counts), features = past sales
#   (28+ days back, so every day of the 28-day window can be forecast at once), rolling averages, price, price changes,
#   SNAP, weekday, month, events, store/department/category.
#
# **Stock-out handling (section 0):** all methods use the *corrected* history (stock-out days filled with estimated
# demand), the boosting model never trains on a flagged day, and accuracy is scored only on clean days.
# A retailer knows which items are currently delisted, so at each forecast date any item already in a zero-sales run
# of 4+ weeks that is improbable given its earlier rate is treated as **inactive** and forecast as zero (using only
# information available on that date). On the last
# window we also train the same model the naive way (raw sales) to show the difference.
#
# **Accuracy measure: RMSSE** (root mean squared scaled error, the M5 metric). Each series' error is divided by the error
# of a naive "same as yesterday" forecast on its own history, so slow and fast sellers are comparable. 1.0 = no better
# than that naive forecast. **WRMSSE** weights series by recent revenue, so errors on big sellers count more.

# %%
STORES = ["CA_1", "TX_1", "WI_1"]
sel = np.where(sales.store_id.isin(STORES).values)[0]
Y = Y_all[sel]; P = P_all[sel]; meta = sales.iloc[sel].reset_index(drop=True)
Yc = Yc_all[sel]; FLAG = FLAG_all[sel]; MISS = MISS_all[sel]
cls_sel = cls[sel]
del Y_all, P_all, Yc_all, FLAG_all, MISS_all, ONSALE_all, Yw, Pw, ly, lp, pre, chg, ctrl, stable, dlp, prices   # free memory
import gc; gc.collect()
S = len(sel)
FOLDS = [N_DAYS - 84, N_DAYS - 56, N_DAYS - 28]     # start index (0-based) of each 28-day test window
H = 28
first_sale = (Y > 0).argmax(1)

def scale_rmsse(y_hist, fs):
    out = np.zeros(len(y_hist))
    for i in range(len(y_hist)):
        h_ = y_hist[i, first_sale[i]:fs]
        out[i] = np.mean(np.diff(h_) ** 2) if len(h_) > 1 else np.nan
    return out

def rmsse(fc, actual, scale, mask=None):
    """Scaled error; with a mask, only clean days (on sale, not a likely stock-out) are scored."""
    if mask is None:
        mask = np.ones(actual.shape, bool)
    mse = np.where(mask, (fc - actual) ** 2, 0).sum(1) / np.maximum(mask.sum(1), 1)
    mse = np.where(mask.sum(1) > 0, mse, np.nan)
    return np.sqrt(mse / np.where(scale > 0, scale, np.nan))

def croston_tsb(y, fs, alpha=0.1, beta=0.1, start=365):
    """Vectorised Croston-SBA and TSB over all series, using the last `start` days before fs."""
    z = np.zeros(len(y)); x = np.ones(len(y)); q = np.full(len(y), 1.0)   # size, interval, since-last
    zt = np.zeros(len(y)); pt = np.zeros(len(y))                          # TSB size, probability
    init = y[:, fs - start - 60: fs - start]
    nzi = (init > 0)
    z[:] = np.where(nzi.any(1), (init * nzi).sum(1) / np.maximum(nzi.sum(1), 1), 0)
    x[:] = np.where(nzi.any(1), 60 / np.maximum(nzi.sum(1), 1), 60)
    zt[:] = z; pt[:] = nzi.mean(1)
    for t in range(fs - start, fs):
        d_ = y[:, t]; pos = d_ > 0
        z = np.where(pos, z + alpha * (d_ - z), z)
        x = np.where(pos, x + alpha * (q - x), x)
        q = np.where(pos, 1, q + 1)
        pt = pt + beta * (pos.astype(float) - pt)
        zt = np.where(pos, zt + alpha * (d_ - zt), zt)
    sba = (1 - alpha / 2) * z / np.maximum(x, 1e-6)
    return sba, pt * zt

# --- feature matrices for the global model (series x day), computed once
def roll_mean(a, w):
    c = np.cumsum(np.nan_to_num(a), axis=1, dtype=np.float64)
    out = np.full(a.shape, np.nan, np.float32)
    out[:, w - 1:] = (c[:, w - 1:] - np.concatenate([np.zeros((a.shape[0], 1)), c[:, :-w]], axis=1)) / w
    return out
def shift(a, k):
    out = np.full(a.shape, np.nan, np.float32); out[:, k:] = a[:, :-k]; return out
D0 = FOLDS[0] - 2 * 364                         # earliest day any model trains on
def build_F(src):
    """Sales-history features from `src` (corrected demand, or raw sales for the comparison model).
    Each feature is cut to the modelling window as soon as it is computed, to keep memory low."""
    cut = lambda a: np.ascontiguousarray(a[:, D0:])
    lag28 = shift(src, 28)
    F = {"lag28": cut(lag28)}
    for k_, lg in [("lag35", 35), ("lag42", 42), ("lag56", 56), ("lag364", 364)]:
        F[k_] = cut(shift(src, lg))
    rm = {}
    for w in (7, 28, 90, 180, 364):
        full = roll_mean(lag28, w)
        if w in (28, 180):
            rm[w] = full
        F[f"rm{w}"] = cut(full)
    F["zero90"] = cut(roll_mean((lag28 == 0).astype(np.float32), 90))
    F["rstd28"] = cut(np.sqrt(np.maximum(roll_mean(lag28 ** 2, 28) - rm[28] ** 2, 0)))
    F["trend"] = cut(rm[28] / np.where(rm[180] > 0, rm[180], np.nan))
    del rm
    F["dow_mean4"] = cut((shift(src, 28) + shift(src, 35) + shift(src, 42) + shift(src, 49)) / 4)   # same weekday, last 4 weeks
    last_sale = np.zeros(src.shape, np.float32); cnt = np.zeros(src.shape[0], np.float32)
    for t in range(N_DAYS):
        cnt = np.where(src[:, t] > 0, 0, cnt + 1); last_sale[:, t] = cnt
    F["days_since_sale"] = cut(shift(last_sale, 28))
    del last_sale, lag28
    order = ["lag28", "lag35", "lag42", "lag56", "lag364", "rm7", "rm28", "rm90", "rm180", "zero90", "rstd28", "rm364",
             "dow_mean4", "trend", "days_since_sale"]
    return {k_: F[k_] for k_ in order}
F = build_F(Yc)
pm = np.nanmean(P, axis=1, keepdims=True)
F["price"] = P[:, D0:]
F["price_rel"] = (P / pm)[:, D0:]
F["price_chg_wk"] = (P / shift(P, 7) - 1)[:, D0:]
F["price_rel_max"] = (P / np.fmax.accumulate(np.nan_to_num(P), axis=1))[:, D0:]
F["age"] = (np.arange(N_DAYS)[None, :] - first_sale[:, None])[:, D0:].astype(np.float32)
cal_f = {"wday": cal.wday.values, "month": cal.month.values, "mday": cal.date.dt.day.values,
         "event": pd.factorize(cal.event_type_1.fillna("none"))[0], "event_name": pd.factorize(cal.event_name_1.fillna("none"))[0]}
snap_mat = np.stack([cal[f"snap_{s_[:2]}"].values for s_ in meta.store_id])
cat_f = {"store": pd.factorize(meta.store_id)[0], "dept": pd.factorize(meta.dept_id)[0], "cat": pd.factorize(meta.cat_id)[0]}
FEATS = list(F) + ["snap"] + list(cal_f) + list(cat_f)
CATS = ["event", "event_name", "store", "dept", "cat", "wday"]

def frame_idx(si, di, Fd=None):
    """Feature table for (series, day) pairs; day indices are absolute."""
    Fd = F if Fd is None else Fd
    cols = {k: Fd[k][si, di - D0] for k in Fd}
    cols["snap"] = snap_mat[si, di]
    for k, a in cal_f.items():
        cols[k] = a[di]
    for k, a in cat_f.items():
        cols[k] = a[si]
    return pd.DataFrame(cols)[FEATS]

def frame(days, Fd=None):
    si = np.repeat(np.arange(S), len(days)); di = np.tile(days, S)
    return frame_idx(si, di, Fd)

def make_model():
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.1, max_iter=800, max_leaf_nodes=127,
                                         min_samples_leaf=200, l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=25,
                                         categorical_features=[FEATS.index(c) for c in CATS], random_state=SEED)

def inactive_at(fs, win=56, min_run=28, thr=1e-3):
    """Items in a long, improbable zero-sales run at the forecast date, using only data before fs."""
    run = np.zeros(S, int); alive = np.ones(S, bool)
    for t in range(fs - 1, max(fs - 400, 0), -1):
        z_ = (Y[:, t] == 0)
        run += alive & z_; alive &= z_
    start = fs - run
    rate = np.array([Y[i, max(start[i] - win, 0):start[i]].mean() if start[i] > 0 else 0 for i in range(S)])
    return (run >= min_run) & (np.exp(-rate * run) < thr)

TRAIN_DAYS = 2 * 364
results, fc_store = [], {}
t0 = time.time()
for fi, fs in enumerate(FOLDS):
    actual = Y[:, fs:fs + H]
    mask = np.isfinite(P[:, fs:fs + H]) & ~FLAG[:, fs:fs + H]          # score only clean days
    scale = scale_rmsse(Yc, fs)
    w_rev = (Yc[:, fs - 28:fs] * np.nan_to_num(P[:, fs - 28:fs])).sum(1); w_rev = w_rev / w_rev.sum()
    fcs = {}
    lw = Yc[:, fs - 7:fs]
    fcs["Seasonal naive"] = np.tile(lw, (1, 4))
    fcs["Moving average (28d)"] = np.repeat(Yc[:, fs - 28:fs].mean(1, keepdims=True), H, axis=1)
    sba, tsb = croston_tsb(Yc, fs)
    fcs["Croston (SBA)"] = np.repeat(sba[:, None], H, axis=1)
    fcs["TSB"] = np.repeat(tsb[:, None], H, axis=1)
    tr_days = np.arange(fs - TRAIN_DAYS, fs)
    on_sale = (first_sale[:, None] <= tr_days[None, :]) & np.isfinite(P[:, tr_days])   # only days the item was on sale
    on_sale &= ~FLAG[:, tr_days]                      # never learn from a likely stock-out or inactive day
    si_all, dj = np.nonzero(on_sale)
    pick = rng.choice(len(si_all), min(len(si_all), 3_000_000), replace=False)
    si_, di_ = si_all[pick], tr_days[dj[pick]]
    del si_all, dj, on_sale
    Xtr = frame_idx(si_, di_); ytr = Y[si_, di_]
    mdl = make_model().fit(Xtr, ytr)
    te_days = np.arange(fs, fs + H)
    gb = mdl.predict(frame(te_days)).reshape(S, H)
    gb = np.where(np.isfinite(P[:, fs:fs + H]), gb, 0)
    fcs["Gradient boosting (global)"] = gb
    inact = inactive_at(fs)
    for k_ in fcs:                                    # same rule for every method, so the comparison stays fair
        fcs[k_] = np.where(inact[:, None], 0, fcs[k_])
    gb = fcs["Gradient boosting (global)"]
    R.setdefault("inactive_at_origin", {})[int(fs)] = int(inact.sum())
    # in-sample fit on the 90 days before the window, for interval calibration (section 4)
    cal_days = np.arange(fs - 90, fs)
    fit90 = mdl.predict(frame(cal_days)).reshape(S, 90)
    fc_store[fs] = {"fcs": fcs, "fit90": fit90, "iters": int(mdl.n_iter_)}
    for name, f_ in fcs.items():
        r_ = rmsse(f_, actual, scale, mask)
        results.append({"fold": fi + 1, "model": name, "rmsse_mean": float(np.nanmean(r_)),
                        "wrmsse": float(np.nansum(w_rev * np.nan_to_num(r_))), "mae": float(np.abs(f_ - actual)[mask].mean()),
                        "bias_pct": float((f_[mask].sum() - actual[mask].sum()) / actual[mask].sum() * 100),
                        **{f"rmsse_{c}": float(np.nanmean(r_[cls_sel == c])) for c in ["Smooth", "Erratic", "Intermittent", "Lumpy"]}})
    print(f"fold {fi+1} done in {time.time()-t0:.0f}s, iters {mdl.n_iter_}")
    if fi == len(FOLDS) - 1:
        # Comparison: the same model trained the naive way, on raw sales including stock-out zeros
        del Xtr, ytr; import gc; gc.collect(); Xtr = ytr = None
        Fraw = build_F(Y)
        for k_ in ["price", "price_rel", "price_chg_wk", "price_rel_max", "age"]:   # non-sales features are identical
            Fraw[k_] = F[k_]
        on_raw = (first_sale[:, None] <= tr_days[None, :]) & np.isfinite(P[:, tr_days])
        si_all, dj = np.nonzero(on_raw)
        pick = rng.choice(len(si_all), min(len(si_all), 3_000_000), replace=False)
        si_r, di_r = si_all[pick], tr_days[dj[pick]]
        m_raw = make_model().fit(frame_idx(si_r, di_r, Fraw), Y[si_r, di_r])
        gb_raw = np.where(np.isfinite(P[:, fs:fs + H]), m_raw.predict(frame(te_days, Fraw)).reshape(S, H), 0)
        gb_raw = np.where(inact[:, None], 0, gb_raw)
        r_raw = rmsse(gb_raw, actual, scale, mask); r_new = rmsse(gb, actual, scale, mask)
        R["raw_vs_corrected"] = {
            "fold": fi + 1,
            "wrmsse_raw_training": float(np.nansum(w_rev * np.nan_to_num(r_raw))),
            "wrmsse_corrected": float(np.nansum(w_rev * np.nan_to_num(r_new))),
            "bias_raw_pct": float((gb_raw[mask].sum() - actual[mask].sum()) / actual[mask].sum() * 100),
            "bias_corrected_pct": float((gb[mask].sum() - actual[mask].sum()) / actual[mask].sum() * 100),
            "bias_raw_fast_movers_pct": float((gb_raw[mask & (cls_sel == "Smooth")[:, None]].sum() / actual[mask & (cls_sel == "Smooth")[:, None]].sum() - 1) * 100),
            "bias_corrected_fast_movers_pct": float((gb[mask & (cls_sel == "Smooth")[:, None]].sum() / actual[mask & (cls_sel == "Smooth")[:, None]].sum() - 1) * 100),
        }
        print(R["raw_vs_corrected"])
        del Fraw, m_raw, si_all, dj
        from sklearn.inspection import permutation_importance
        sm = rng.choice(S * H, 30000, replace=False)
        Xte = frame(te_days)
        pi = permutation_importance(mdl, Xte.iloc[sm], Yc[:, te_days].ravel()[sm], n_repeats=3, random_state=SEED,
                                    scoring="neg_mean_squared_error")
        imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
        R["feature_importance_top10"] = (imp.head(10) / imp.clip(lower=0).sum()).round(4).to_dict()
        del Xte
    del Xtr, ytr

res = pd.DataFrame(results)
res.to_csv(f"{OUT}/backtest_by_fold.csv", index=False)
summ = res.groupby("model").mean(numeric_only=True).drop(columns="fold").sort_values("wrmsse")
summ.to_csv(f"{OUT}/backtest_summary.csv")
R["backtest"] = summ.round(4).reset_index().to_dict(orient="records")
best, naive_ = summ.loc["Gradient boosting (global)"], summ.loc["Seasonal naive"]
R["backtest_headline"] = {"gb_wrmsse": float(best.wrmsse), "naive_wrmsse": float(naive_.wrmsse),
                          "improvement_vs_naive_pct": float((1 - best.wrmsse / naive_.wrmsse) * 100),
                          "improvement_vs_ma_pct": float((1 - best.wrmsse / summ.loc["Moving average (28d)"].wrmsse) * 100),
                          "gb_bias_pct": float(best.bias_pct)}
print(summ.round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
order_m = summ.index.tolist()[::-1]
ax[0].barh(order_m, summ.loc[order_m, "wrmsse"], color=[BLUE if "Gradient" in m else GREY for m in order_m])
for i, m in enumerate(order_m):
    ax[0].text(summ.loc[m, "wrmsse"] + 0.01, i, f"{summ.loc[m, 'wrmsse']:.3f}", va="center", fontsize=8)
ax[0].set(xlabel="WRMSSE (lower is better), average of 3 windows", title="Forecast accuracy, backtested")
ax[0].tick_params(axis="y", labelsize=8)
cl_cols = ["rmsse_Smooth", "rmsse_Erratic", "rmsse_Intermittent", "rmsse_Lumpy"]
mods = ["Seasonal naive", "Moving average (28d)", "TSB", "Gradient boosting (global)"]
xx = np.arange(4)
for i, m in enumerate(mods):
    ax[1].bar(xx + (i - 1.5) * 0.2, summ.loc[m, cl_cols], 0.2, label=m, color=[GREY, AMBER, PURPLE, BLUE][i])
ax[1].set_xticks(xx, ["Smooth", "Erratic", "Intermittent", "Lumpy"])
ax[1].set(ylabel="Average RMSSE", title="Accuracy by demand type"); ax[1].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/03_forecast_backtest.png"); plt.close()

# %% [markdown]
# ## 4. How uncertain is each forecast? (prediction intervals)
# **Why:** safety stock protects against the gap between forecast and reality. If the stated "95% upper bound" is
# exceeded 15% of the time, stores run out far more often than planned. So the range must be **calibrated**.
#
# **Method:** treat each day's demand as a **negative binomial** count (like Poisson, but allows more spread, which
# retail demand always has). Its mean is the model forecast; its extra spread k is estimated per series from how far
# the model missed in the 90 days before the window: `variance = mean + mean²/k`. We compare its coverage with a
# Poisson (no extra spread) and a normal approximation, on the 3 test windows.

# %%
def nb_k(y, mu, m=None):
    m = np.ones(y.shape, bool) if m is None else m
    num = np.where(m, mu ** 2, 0).sum(1); den = np.where(m, (y - mu) ** 2 - mu, 0).sum(1)
    return np.clip(np.where(den > 0, num / np.maximum(den, 1e-9), 1e4), 0.05, 1e4)

QS = [0.5, 0.8, 0.9, 0.95, 0.99]
cov_rows = []
for fs in FOLDS:
    mu = np.maximum(fc_store[fs]["fcs"]["Gradient boosting (global)"], 1e-4)
    clean90 = np.isfinite(P[:, fs - 90:fs]) & ~FLAG[:, fs - 90:fs]
    k = nb_k(Y[:, fs - 90:fs], np.maximum(fc_store[fs]["fit90"], 1e-4), clean90)
    fc_store[fs]["k"] = k
    act = Y[:, fs:fs + H]
    onsale = np.isfinite(P[:, fs:fs + H]) & ~FLAG[:, fs:fs + H]       # clean days only
    sd_res = np.sqrt(np.where(clean90, (Y[:, fs - 90:fs] - fc_store[fs]["fit90"]) ** 2, 0).sum(1) / np.maximum(clean90.sum(1), 1))
    for q in QS:
        p_ = k[:, None] / (k[:, None] + mu)
        nbq = nbinom.ppf(q, k[:, None], p_)
        poq = poisson.ppf(q, mu)
        noq = np.maximum(mu + norm.ppf(q) * sd_res[:, None], 0)
        cov_rows.append({"fold_start": fs, "q": q, "negative_binomial": float((act <= nbq)[onsale].mean()),
                         "poisson": float((act <= poq)[onsale].mean()), "normal": float((act <= noq)[onsale].mean())})
cov = pd.DataFrame(cov_rows).groupby("q").mean().drop(columns="fold_start")
cov.to_csv(f"{OUT}/interval_coverage.csv")
R["coverage"] = cov.round(4).reset_index().to_dict(orient="records")
print(cov.round(3))
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot([0.45, 1], [0.45, 1], ls=":", color="black", lw=0.8, label="Perfect calibration")
for col, c_ in [("negative_binomial", BLUE), ("poisson", AMBER), ("normal", GREY)]:
    ax.plot(cov.index, cov[col], marker="o", color=c_, label=col.replace("_", " ").title())
ax.set(xlabel="Target quantile (e.g. 0.95 = '95% of days below this')", ylabel="Actual share of days below",
       title="Are the uncertainty ranges honest?")
ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/04_interval_calibration.png"); plt.close()

# %% [markdown]
# ## 5. Do the numbers add up? (hierarchical forecasting)
# **Why:** a store manager plans staff from the store total, a buyer orders by department, the replenishment system
# orders by item. If those three forecasts don't agree, people stop trusting them.
#
# **Approaches compared** at 4 levels (total of the 3 stores, store, store x department, item):
# * **Bottom-up:** sum the item forecasts. Always adds up, but item noise can add up badly.
# * **Direct:** a separate model at each level. Accurate at that level, but levels disagree.
# * **Top-down:** forecast the total, split it by each item's recent sales share.
# We report RMSSE at each level, and how far the direct forecasts fail to add up. Aggregates are scored against
# *demand* (sales with stock-out days filled in, section 0), since that is what planners need to forecast.

# %%
lvl_keys = {"Total (3 stores)": np.zeros(S, int), "Store": pd.factorize(meta.store_id)[0],
            "Store x department": pd.factorize(meta.store_id + "|" + meta.dept_id)[0]}
def agg(mat, key):
    G = key.max() + 1; out = np.zeros((G, mat.shape[1]), np.float64)
    np.add.at(out, key, mat); return out
hier = []
for fs in FOLDS:
    act = Yc[:, fs:fs + H]; gbf = fc_store[fs]["fcs"]["Gradient boosting (global)"]   # truth = demand estimate
    share = Yc[:, fs - 28:fs].sum(1) / max(Yc[:, fs - 28:fs].sum(), 1)
    for lvl, key in lvl_keys.items():
        A = agg(Yc, key)
        sc = np.array([np.mean(np.diff(A[g, :fs]) ** 2) for g in range(A.shape[0])])
        act_l = A[:, fs:fs + H]
        bu = agg(gbf, key)
        # direct: seasonal-naive-with-trend benchmark replaced by a small global boosting model on the aggregated series
        hist = A[:, :fs]
        Xa, ya = [], []
        for g in range(A.shape[0]):
            for t in range(fs - 2 * 364, fs):
                Xa.append([hist[g, t - 28], hist[g, t - 35], hist[g, t - 364], hist[g, t - 56:t - 28].mean(),
                           hist[g, t - 118:t - 28].mean(), cal.wday.values[t], cal.month.values[t],
                           cal_f["event"][t], cal[f"snap_{STORES[0][:2]}"].values[t], g])
                ya.append(hist[g, t])
        Xa, ya = np.array(Xa, float), np.array(ya, float)
        mA = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=SEED).fit(Xa, ya)
        Xt = np.array([[A[g, t - 28], A[g, t - 35], A[g, t - 364], A[g, t - 56:t - 28].mean(), A[g, t - 118:t - 28].mean(),
                        cal.wday.values[t], cal.month.values[t], cal_f["event"][t], cal[f"snap_{STORES[0][:2]}"].values[t], g]
                       for g in range(A.shape[0]) for t in range(fs, fs + H)], float)
        direct = mA.predict(Xt).reshape(A.shape[0], H)
        if lvl == "Total (3 stores)":
            total_direct = direct[0]
        td = agg(share[:, None] * total_direct[None, :], key)
        for name, f_ in [("Bottom-up", bu), ("Direct", direct), ("Top-down", td)]:
            hier.append({"fold_start": fs, "level": lvl, "method": name,
                         "rmsse": float(np.nanmean(np.sqrt(np.mean((f_ - act_l) ** 2, 1) / sc)))})
    item_sc = scale_rmsse(Yc, fs)
    td_item = share[:, None] * total_direct[None, :]
    for name, f_ in [("Bottom-up", gbf), ("Direct", gbf), ("Top-down", td_item)]:
        hier.append({"fold_start": fs, "level": "Item", "method": name, "rmsse": float(np.nanmean(rmsse(f_, act, item_sc)))})
    fc_store[fs]["total_direct"] = total_direct
hdf = pd.DataFrame(hier).groupby(["level", "method"]).rmsse.mean().unstack()
hdf = hdf.reindex(["Total (3 stores)", "Store", "Store x department", "Item"])
hdf.to_csv(f"{OUT}/hierarchy_rmsse.csv")
incoh = float(np.mean([abs(fc_store[fs]["total_direct"].sum() - fc_store[fs]["fcs"]["Gradient boosting (global)"].sum())
                       / fc_store[fs]["total_direct"].sum() for fs in FOLDS]))
R["hierarchy"] = {"rmsse": hdf.round(4).reset_index().to_dict(orient="records"), "direct_total_vs_item_sum_gap": incoh}
print(hdf.round(3)); print("direct vs bottom-up total gap", incoh)

fig, ax = plt.subplots(figsize=(7, 3.8))
xx = np.arange(len(hdf))
for i, (m, c_) in enumerate([("Bottom-up", BLUE), ("Direct", GREY), ("Top-down", AMBER)]):
    ax.bar(xx + (i - 1) * 0.27, hdf[m], 0.27, color=c_, label=m)
ax.set_xticks(xx, hdf.index, fontsize=8)
ax.set(ylabel="RMSSE (lower is better)", title="Bottom-up item forecasts hold up at every level")
ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/05_hierarchy.png"); plt.close()

# %%
# Demand used in the inventory replay: recorded sales, except on likely stock-out days, where we draw the missed
# demand from a Poisson with the estimated rate (so the replay sees realistic, not smoothed, demand).
Yd = np.where(FLAG, rng.poisson(MISS), Y).astype(np.float32)   # long (inactive) runs have MISS = 0, so stay 0
np.savez_compressed(f"{OUT}/cache/forecasts.npz", Y=Y, Yc=Yc, Yd=Yd, FLAG=FLAG, P=P, folds=np.array(FOLDS),
                    **{f"gb_{fs}": fc_store[fs]["fcs"]["Gradient boosting (global)"] for fs in FOLDS},
                    **{f"ma_{fs}": fc_store[fs]["fcs"]["Moving average (28d)"] for fs in FOLDS},
                    **{f"tsb_{fs}": fc_store[fs]["fcs"]["TSB"] for fs in FOLDS},
                    **{f"sn_{fs}": fc_store[fs]["fcs"]["Seasonal naive"] for fs in FOLDS},
                    **{f"k_{fs}": fc_store[fs]["k"] for fs in FOLDS},
                    **{f"fit90_{fs}": fc_store[fs]["fit90"] for fs in FOLDS})
meta.assign(demand_class=cls_sel).to_csv(f"{OUT}/cache/meta.csv", index=False)
with open(f"{OUT}/results_forecasting.json", "w") as f:
    json.dump(R, f, indent=2, default=float)
print("done")
