# %% [markdown]
# # Part 2: From forecast to stock decision
# **Why this part exists:** a 2% better forecast means nothing to a store manager. What matters is how much stock
# sits on the shelf and how many sales are lost. Here we turn each forecast into an ordering rule, replay the last
# 84 days of demand through it, and count the money. The replayed demand is recorded sales **plus the demand estimated
# to have been missed on likely stock-out days** (Part 1, section 0); replaying raw sales would hide exactly the lost
# sales we are trying to count.
#
# **Setting (assumptions, stated up front)**
# * Each item-store is reordered **once a week** (review period R = 7 days) and orders arrive **3 days** later (lead time L).
# * **Order-up-to rule:** each week, order enough to bring stock on hand + on order up to a target level S. S must cover
#   demand over the next L + R = 10 days with a chosen probability (the **service target**, e.g. 95%).
# * **Unmet demand is lost** (a shopper who finds an empty shelf buys elsewhere).
# * **Costs:** a lost sale costs its gross margin (**25% of price**); holding stock costs **25% of its value per year**
#   (capital, space, shrinkage, waste), i.e. about 0.07% per day.
#
# **Policies compared**
# | Policy | Forecast of the mean | How the buffer (safety stock) is set |
# |---|---|---|
# | A. Textbook | 28-day moving average | Normal distribution: z × σ × √(L+R), σ = recent daily std |
# | B. Better forecast only | Gradient boosting (Part 1) | Same normal formula, σ = recent forecast error |
# | C. Better forecast + honest uncertainty | Gradient boosting | Negative binomial quantile over the 10 days (Part 1, section 4) |

# %%
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import nbinom, norm

warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT_DIR", "results")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
BLUE, RED, GREY, GREEN, AMBER, PURPLE = "#1f5fa8", "#c0392b", "#8c8c8c", "#2e8b57", "#d68910", "#7d3c98"
Z = np.load(f"{OUT}/cache/forecasts.npz")
Y, P, FOLDS = Z["Y"], Z["P"], list(Z["folds"])
Yc, Yd, FLAG = Z["Yc"], Z["Yd"], Z["FLAG"]
# Yc = sales with likely stock-out days filled by expected demand (history the planner should use)
# Yd = the demand replayed through each policy: recorded sales, plus a random draw of the missed demand on stock-out days
meta = pd.read_csv(f"{OUT}/cache/meta.csv")
S_, N_DAYS = Y.shape
H = 28
R = {}

# %% [markdown]
# ## Where does the better forecast pay off?
# **Why:** Part 1 found gradient boosting only ~2% better than a moving average at the single item-day level, where demand
# is mostly random noise. Ordering, staffing and space decisions are also made at higher levels, so we compare methods
# after adding item forecasts up to store-department, store and total level (bottom-up), scored against demand
# (sales with stock-out days filled in).

# %%
keys = {"Item": np.arange(S_), "Store x department": pd.factorize(meta.store_id + "|" + meta.dept_id)[0],
        "Store": pd.factorize(meta.store_id)[0], "Total (3 stores)": np.zeros(S_, int)}
def agg(mat, key):
    out = np.zeros((key.max() + 1, mat.shape[1])); np.add.at(out, key, mat); return out
lvl_rows = []
for fs in FOLDS:
    for lvl, key in keys.items():
        A = agg(Yc, key)
        sc = np.array([np.mean(np.diff(A[g, (A[g] > 0).argmax():fs]) ** 2) for g in range(A.shape[0])])
        act = A[:, fs:fs + H]
        for name, pre in [("Gradient boosting", "gb"), ("Moving average (28d)", "ma"), ("TSB", "tsb"), ("Seasonal naive", "sn")]:
            f_ = agg(Z[f"{pre}_{fs}"], key)
            lvl_rows.append({"level": lvl, "model": name, "rmsse": float(np.nanmean(np.sqrt(np.mean((f_ - act) ** 2, 1) / np.where(sc > 0, sc, np.nan))))})
lvl = pd.DataFrame(lvl_rows).groupby(["level", "model"]).rmsse.mean().unstack().reindex(list(keys))
lvl["gb_vs_ma_pct"] = (1 - lvl["Gradient boosting"] / lvl["Moving average (28d)"]) * 100
lvl.to_csv(f"{OUT}/accuracy_by_level.csv")
R["accuracy_by_level"] = lvl.round(4).reset_index().to_dict(orient="records")
print(lvl.round(3))
fig, ax = plt.subplots(figsize=(7, 3.6))
xx = np.arange(len(lvl))
for i, (m, c_) in enumerate([("Seasonal naive", GREY), ("Moving average (28d)", AMBER), ("TSB", PURPLE), ("Gradient boosting", BLUE)]):
    ax.bar(xx + (i - 1.5) * 0.2, lvl[m], 0.2, color=c_, label=m)
for i, v in enumerate(lvl.gb_vs_ma_pct):
    ax.text(i + 0.3, lvl["Gradient boosting"].iloc[i] + 0.02, f"-{v:.0f}%\nvs MA", fontsize=7, ha="center")
ax.set_xticks(xx, lvl.index, fontsize=8)
ax.set(ylabel="RMSSE (lower is better)", title="Better forecasts matter more as you aggregate")
ax.legend(frameon=False, fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(f"{OUT}/09_accuracy_by_level.png"); plt.close()

MARGIN, HOLD_YEAR = 0.25, 0.25
price = np.nan_to_num(np.nanmean(P[:, -84:], axis=1), nan=np.nanmedian(P[:, -84:]))
cu = MARGIN * price                     # cost of one lost sale
co = HOLD_YEAR / 365 * price            # cost of holding one unit for one day

def nb_quantile(mean, var, q):
    """Negative binomial with the given mean and variance (moment-matched); Poisson-like if var <= mean."""
    mean = np.maximum(mean, 1e-6)
    k = np.where(var > mean * 1.0001, mean ** 2 / np.maximum(var - mean, 1e-9), 1e6)
    return nbinom.ppf(q, k, k / (k + mean))

def build_targets(policy, q, L, Rv, sub=slice(None)):
    """Order-up-to level for every series at every weekly review day in the 84-day test period."""
    targets = {}
    days_ = L + Rv
    for fs in FOLDS:
        if policy == "A":
            mu = Z[f"ma_{fs}"][sub]
            sd = Yc[sub, fs - 90:fs].std(1)
        elif policy in ("B", "C"):
            mu = Z[f"gb_{fs}"][sub]
            sd = np.sqrt(np.mean((Yc[sub, fs - 90:fs] - Z[f"fit90_{fs}"][sub]) ** 2, axis=1))
        elif policy == "T":                         # TSB (for the spare-parts analogue)
            mu = Z[f"tsb_{fs}"][sub]
            hist = Yc[sub, fs - 90:fs]; m_, v_ = hist.mean(1), hist.var(1)
        ext = np.concatenate([mu, np.repeat(mu[:, -7:].mean(1, keepdims=True), days_, axis=1)], axis=1)
        for r0 in range(0, H, 7):
            t = fs + r0
            M = ext[:, r0 + 1: r0 + 1 + days_].sum(1)
            if policy in ("A", "B"):
                Sx = M + norm.ppf(q) * sd * np.sqrt(days_)
            elif policy == "C":
                k = Z[f"k_{fs}"][sub]
                var = (ext[:, r0 + 1: r0 + 1 + days_] + ext[:, r0 + 1: r0 + 1 + days_] ** 2 / k[:, None]).sum(1)
                Sx = nb_quantile(M, var, q)
            elif policy == "T":
                k = np.where(v_ > m_, m_ ** 2 / np.maximum(v_ - m_, 1e-9), 1e6)
                var = M + M ** 2 / (np.clip(k, 1e-3, 1e6) * days_)          # spread of a sum of `days_` NB days
                Sx = nb_quantile(M, var, q)
            targets[t] = np.ceil(np.maximum(Sx, 0))
    return targets

def simulate(targets, L, sub=slice(None), lost_cost=None, demand=None):
    y = (Yd if demand is None else demand)[sub]; pr, cu_, co_ = price[sub], (cu[sub] if lost_cost is None else lost_cost), co[sub]
    start, end = FOLDS[0], FOLDS[-1] + H
    onhand = targets[start].copy()                  # start each policy at its own target level
    pipeline = {}
    sold = lost = held = 0.0
    sold_v, lost_c, hold_c, inv_val, demand_tot = 0.0, 0.0, 0.0, 0.0, 0.0
    stockout_days = 0; item_days = 0
    cyc_lost = np.zeros(y.shape[0], bool); cyc_ok = cyc_n = 0
    for t in range(start, end):
        if (t - start) % 7 == 0 and t > start:            # close a review cycle
            cyc_ok += (~cyc_lost).sum(); cyc_n += len(cyc_lost); cyc_lost[:] = False
        if t in pipeline:
            onhand += pipeline.pop(t)
        if t in targets and t > start:
            ip = onhand + sum(v for k_, v in pipeline.items())
            pipeline[t + L] = pipeline.get(t + L, 0) + np.maximum(targets[t] - ip, 0)
        d_ = y[:, t]
        s_ = np.minimum(d_, onhand); l_ = d_ - s_
        onhand = onhand - s_
        sold += s_.sum(); lost += l_.sum(); demand_tot += d_.sum()
        lost_c += (l_ * cu_).sum(); hold_c += (onhand * co_).sum(); inv_val += (onhand * pr).sum()
        stockout_days += ((onhand == 0) & (d_ >= 0)).sum(); item_days += len(d_)
        cyc_lost |= l_ > 0
    n_days = end - start
    return {"fill_rate": sold / demand_tot, "lost_units": lost, "lost_margin": lost_c, "holding_cost": hold_c,
            "total_cost": lost_c + hold_c, "avg_inventory_value": inv_val / n_days,
            "cycle_service": (cyc_ok + (~cyc_lost).sum()) / (cyc_n + len(cyc_lost)), "share_days_empty": stockout_days / item_days}

QGRID = [0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
L, RV = 3, 7
rows = []
for pol in ["A", "B", "C"]:
    for q in QGRID:
        r_ = simulate(build_targets(pol, q, L, RV), L)
        rows.append({"policy": pol, "target": q, **r_})
        print(pol, q, round(r_["fill_rate"], 4), round(r_["avg_inventory_value"]), round(r_["total_cost"]))
sim = pd.DataFrame(rows)
sim.to_csv(f"{OUT}/inventory_simulation.csv", index=False)

# %% [markdown]
# ### Reading the results
# * **Frontier:** for each policy, plot fill rate (share of demand served) against average stock value. A better policy
#   gives the same fill rate with less stock.
# * **Inventory saved at equal service:** interpolate each policy's stock value at the same fill rate.
# * **Cost-optimal target:** the newsvendor rule says the best target is the *critical ratio*
#   `cu / (cu + co × R)` = 0.25 / (0.25 + 0.25/365 × 7) ≈ 0.98: when stock is cheap to hold relative to the margin lost,
#   it pays to rarely run out. We check this against the simulated total cost.

# %%
def stock_at_fill(pol, f):
    s = sim[sim.policy == pol].sort_values("fill_rate")
    return float(np.interp(f, s.fill_rate, s.avg_inventory_value))
ref_fill = [0.95, 0.97]          # every policy reaches these fill rates, so no extrapolation is needed
saving = {f"{int(f*100)}": {"A": stock_at_fill("A", f), "B": stock_at_fill("B", f), "C": stock_at_fill("C", f)} for f in ref_fill}
for k_, v_ in saving.items():
    v_["C_vs_A_pct"] = (1 - v_["C"] / v_["A"]) * 100; v_["B_vs_A_pct"] = (1 - v_["B"] / v_["A"]) * 100
best = sim.loc[sim.groupby("policy").total_cost.idxmin()].set_index("policy")
# What if we had replayed raw sales (stock-out zeros treated as zero demand)? The same policy looks better than it is.
tq = float(best.loc["B", "target"])
raw_view = simulate(build_targets("B", tq, L, RV), L, demand=Y)
R["sales_vs_demand_view"] = {"policy": "B", "target": tq,
                             "fill_rate_on_raw_sales": raw_view["fill_rate"], "fill_rate_on_demand": float(best.loc["B", "fill_rate"]),
                             "lost_margin_on_raw_sales": raw_view["lost_margin"], "lost_margin_on_demand": float(best.loc["B", "lost_margin"]),
                             "hidden_lost_margin_pct": float((1 - raw_view["lost_margin"] / best.loc["B", "lost_margin"]) * 100)}
print(R["sales_vs_demand_view"])
cr = MARGIN / (MARGIN + HOLD_YEAR / 365 * RV)
achieved = sim[sim.target.isin([0.9, 0.95, 0.98])].pivot(index="target", columns="policy", values="cycle_service")
R["inventory"] = {"lead_time": L, "review_days": RV, "margin": MARGIN, "holding_per_year": HOLD_YEAR, "critical_ratio": cr,
                  "series": int(S_), "days": 84, "inventory_at_equal_fill": saving,
                  "best_by_policy": best[["target", "fill_rate", "avg_inventory_value", "lost_margin", "holding_cost", "total_cost"]].round(4).reset_index().to_dict(orient="records"),
                  "cost_saving_C_vs_A_pct": float((1 - best.loc["C", "total_cost"] / best.loc["A", "total_cost"]) * 100),
                  "cost_saving_B_vs_A_pct": float((1 - best.loc["B", "total_cost"] / best.loc["A", "total_cost"]) * 100),
                  "achieved_fill_by_target": achieved.round(4).reset_index().to_dict(orient="records")}
print(json.dumps({k: v for k, v in R["inventory"].items() if k != "best_by_policy"}, default=float))
print(best[["target", "fill_rate", "cycle_service", "avg_inventory_value", "total_cost"]].round(4))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
labs = {"A": "A. Moving average + normal buffer", "B": "B. Boosting + normal buffer", "C": "C. Boosting + neg. binomial buffer"}
for pol, c_ in [("A", GREY), ("B", AMBER), ("C", BLUE)]:
    s = sim[sim.policy == pol].sort_values("target")
    ax[0].plot(s.avg_inventory_value / 1000, s.fill_rate * 100, marker="o", ms=3, color=c_, label=labs[pol])
ax[0].set(xlabel="Average stock on hand ($ thousand, 3 stores)", ylabel="Fill rate (% of demand served)",
          title="Same service with less stock")
ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
ax[0].set_ylim(max(80, sim.fill_rate.min() * 100 - 1), 100)
for pol, c_ in [("A", GREY), ("B", AMBER), ("C", BLUE)]:
    s = sim[sim.policy == pol].sort_values("target")
    ax[1].plot(s.target, s.total_cost / 1000, marker="o", ms=3, color=c_, label=labs[pol])
ax[1].axvline(cr, color="black", ls="--", lw=0.8); ax[1].text(cr, ax[1].get_ylim()[1] * 0.95, " critical ratio", fontsize=8, ha="right")
ax[1].set(xlabel="Service target used to set stock", ylabel="Lost margin + holding cost ($ thousand, 84 days)",
          title="Total cost by service target")
plt.tight_layout(); plt.savefig(f"{OUT}/06_inventory_frontier.png"); plt.close()

# %% [markdown]
# ### Does the policy deliver the service it promises?
# **Why:** the service target is a *cycle service level*: "in 95% of weekly cycles, this item should not run out".
# If the method behind the buffer is wrong, the real number is lower and the business finds out from empty shelves.
# We measure the share of item-weeks with no lost sale.

# %%
fig, ax = plt.subplots(figsize=(5.5, 3.8))
xx = np.arange(len(achieved))
for i, (pol, c_) in enumerate([("A", GREY), ("B", AMBER), ("C", BLUE)]):
    ax.bar(xx + (i - 1) * 0.27, achieved[pol] * 100, 0.27, color=c_, label=labs[pol])
for i, t_ in enumerate(achieved.index):
    ax.plot([i - 0.45, i + 0.45], [t_ * 100] * 2, color="black", lw=1)
ax.set_xticks(xx, [f"Target {int(t*100)}%" for t in achieved.index])
ax.set_ylim(max(50, achieved.values.min() * 100 - 5), 100); ax.set(ylabel="% of item-weeks with no stock-out", title="Promised vs delivered service")
ax.legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/07_promised_vs_delivered.png"); plt.close()

# %% [markdown]
# ## Spare-parts analogue (e.g. a car-maker's after-sales parts)
# **Why:** after-sales spare parts (e.g. at Mercedes-Benz) have **lumpy** demand: long gaps, then a burst. Lead
# times are long (supplier → regional warehouse) and a stock-out is expensive (a car waiting in the workshop).
# We do *not* have spare-parts data, so we **use the M5 items classed "Lumpy" in Part 1 as a stand-in** with
# spare-parts economics, and say so wherever the result is shown:
# * lead time **14 days**, weekly review; a stock-out costs **3x the part's price** (vehicle-off-road cost, goodwill);
#   holding cost 25%/year.
# * Compare the textbook normal buffer with TSB and gradient boosting using negative-binomial buffers.

# %%
lumpy = np.where(meta.demand_class.values == "Lumpy")[0]
L_sp = 14
stockout_cost = 3.0 * price[lumpy]
cr_sp = 3.0 / (3.0 + HOLD_YEAR / 365 * RV)
sp_rows = []
for pol in ["A", "T", "C"]:
    for q in [0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]:
        r_ = simulate(build_targets(pol, q, L_sp, RV, sub=lumpy), L_sp, sub=lumpy, lost_cost=stockout_cost)
        sp_rows.append({"policy": pol, "target": q, **r_})
sp = pd.DataFrame(sp_rows)
sp.to_csv(f"{OUT}/spare_parts_analogue.csv", index=False)
sp_best = sp.loc[sp.groupby("policy").total_cost.idxmin()].set_index("policy")
R["spare_parts"] = {"series": int(len(lumpy)), "lead_time": L_sp, "stockout_cost_x_price": 3.0, "critical_ratio": cr_sp,
                    "best": sp_best[["target", "fill_rate", "avg_inventory_value", "total_cost"]].round(4).reset_index().to_dict(orient="records"),
                    "cycle_service_at_95": sp[sp.target == 0.95].set_index("policy").cycle_service.round(4).to_dict(),
                    "cycle_service_at_99": sp[sp.target == 0.99].set_index("policy").cycle_service.round(4).to_dict(),
                    "cost_saving_C_vs_A_pct": float((1 - sp_best.loc["C", "total_cost"] / sp_best.loc["A", "total_cost"]) * 100),
                    "cost_saving_T_vs_A_pct": float((1 - sp_best.loc["T", "total_cost"] / sp_best.loc["A", "total_cost"]) * 100)}
print(R["spare_parts"])
fig, ax = plt.subplots(figsize=(6.5, 3.9))
sl = {"A": "Moving average + normal", "T": "TSB + neg. binomial", "C": "Boosting + neg. binomial"}
for pol, c_ in [("A", GREY), ("T", PURPLE), ("C", BLUE)]:
    s = sp[sp.policy == pol].sort_values("target")
    ax.plot(s.avg_inventory_value / 1000, s.fill_rate * 100, marker="o", ms=3, color=c_, label=sl[pol])
ax.set(xlabel="Average stock value ($ thousand)", ylabel="Fill rate (%)",
       title="Spare-parts analogue (lumpy M5 items, 14-day lead time)")
ax.title.set_fontsize(10)
ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/08_spare_parts_analogue.png"); plt.close()

# %%
with open(f"{OUT}/results_inventory.json", "w") as f:
    json.dump(R, f, indent=2, default=float)
print("done")
