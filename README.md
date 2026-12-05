# From demand forecasts to stock decisions (Walmart M5)

I'm Sowmya, a Business Analytics student at IISc ([portfolio](https://sowmya-narayana-portfolio.netlify.app/m5.html)). This project forecasts daily demand for Walmart products and then checks whether a better forecast actually leads to better stocking decisions.

## Why I picked this

Forecasting competitions score models on error. A store manager cares about other things: are the shelves full, and how much cash is sitting in the back room. I wanted to connect the two and see whether a fancier model is worth it once you count stock and cost.

The most interesting part wasn't planned. My first summary said 61% of item-days had zero sales, and that didn't sit right with me. Some of those zeros are clearly empty shelves, not a lack of demand. So I went back and built a stock-out check before doing anything else, and it changed several of the results.

## Questions I wanted to answer

1. What does demand look like? How much is steady and how much is patchy, and what moves it: food-stamp (SNAP) days, price cuts, holidays?
2. When an item sells nothing for a stretch of days, was the shelf empty? How much demand is lost that way?
3. Does a machine-learning model beat what retailers already use (moving averages, Croston for slow sellers)? At item, department or store level?
4. Do the forecast ranges hold up? Safety stock depends on them.
5. If I replay real demand through different ordering rules, which one costs least in lost sales plus stock held?

## The data

I used the [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) data on Kaggle, which is real Walmart data. It has daily unit sales for 3,049 products in 10 stores across California, Texas and Wisconsin, from Jan 2011 to May 2016 (1,941 days).

| File | What's in it | What I used it for |
|---|---|---|
| `sales_train_evaluation.csv` | One row per product and store, one column per day of sales | The history I forecast |
| `sell_prices.csv` | Weekly price per product per store | Price-cut effects, revenue weights, and whether an item was on sale at all |
| `calendar.csv` | Dates, holidays, events, and SNAP days by state | Calendar features and the SNAP analysis |

The stock-out check and the demand analysis cover all 10 stores. The forecasting models for all of them didn't fit in memory (it crashed twice before I trimmed it down). So the models and the inventory simulation use one store per state: CA_1, TX_1 and WI_1, which is 9,147 product–store series. The data isn't included here; "How to run" has the download steps.

## What I did

1. **Found likely stock-outs.** For each stretch of zero sales while the item was priced, I asked how likely a gap that long is, given that item's usual sales and how much they jump around. Short, unlikely gaps I treated as empty shelves and estimated what was missed. Very long gaps I treated as items that had been dropped.
   - My first version used a simple Poisson test. It flagged too many normal quiet days on volatile items, so I switched to a negative binomial.
2. **Looked at demand.** I sorted series into steady, intermittent and lumpy, and measured SNAP-day and price-cut effects against same-store comparisons.
3. **Forecast 28 days ahead** with one gradient-boosting model across all series, trained on the corrected demand. I compared it with seasonal naive, moving average, Croston and TSB in a rolling backtest: train on the past, forecast the next four weeks, repeat three times.
4. **Checked the ranges** (negative binomial vs normal), and checked that item forecasts add up sensibly to store totals.
5. **Simulated ordering.** I replayed 84 days of demand through three ordering rules and counted lost margin and holding cost. I did it again for lumpy, spare-parts-like items with a longer lead time.
6. **Wrote it up** as a memo to an imaginary head of supply chain: [`M5_Inventory_Memo.pdf`](M5_Inventory_Memo.pdf).

![Detecting likely stock-outs, and the demand they hide](results/00_stockouts.png)
*Detecting likely stock-outs, and the demand they hide.*

## Results

| | Result |
|---|---|
| Sales ≠ demand | **61%** of item-store-days record zero sales, but 24% of those zeros sit in runs too long to be chance: 4% look like **stock-outs** (runs of up to 4 weeks, median 9 days) and 20% like delisted or inactive items. 84% of item-stores have at least one such run |
| Lost demand | Stock-outs cost an estimated **3.4% of demand** (about $2.9M of revenue over 2 years in 10 stores); Foods 3.8% |
| Demand shape (clean days) | True zero-demand days: **54%**. 71% of series are *intermittent*, 12% *lumpy*, 13% *smooth* (the smooth ones sell 46% of units). The top 20% of item-stores sell 67% of units |
| SNAP days | Food sales rise **13% (CA), 19% (TX), 33% (WI)** on food-stamp days; non-food barely moves |
| Price | A price cut of 10% or more (avg -29%) lifts units **31%** against a same-store control (implied elasticity -0.8). Price *rises* show a positive association, which is a confounding warning, not a causal effect |
| Training on demand, not sales | On the last window, the model trained on raw sales under-forecast clean-day demand by 9.7% (WRMSSE 0.826); trained on corrected demand: -4.1% (WRMSSE 0.813) |
| Forecast accuracy, item level | Gradient boosting WRMSSE **0.809** vs moving average 0.836 (3.2% better) and seasonal naive 1.072 (25% better). Item-day demand is mostly noise |
| Forecast accuracy, when aggregated | Summed to store level, boosting has **61% lower error** than the moving average (68% lower at total level) |
| Uncertainty | Negative-binomial "95%" bounds held **95.9%** of the time; the textbook normal bound only 91.7% |
| Hierarchy | Adding item forecasts up (bottom-up) beats forecasting the total directly (RMSSE 0.39 vs 0.42), and the numbers always agree |
| Inventory | Replaying *demand* (sales + estimated missed demand), the best boosting policy cuts lost margin + holding cost by **23%** vs the textbook policy (about $16,716 per store per year). At a 97% fill rate it needs 19% less stock. Its negative-binomial variant (C) was not better for the full retail range (-1% vs textbook) |
| Service vs target | Every policy under-delivers its promised service (target 95% → 92.6% to 94.3% achieved). Planners should set targets knowing this |
| Spare-parts analogue (labelled) | For lumpy demand with a 14-day lead time, boosting + negative-binomial buffers cut cost **22%** vs textbook, with fill rate 95.6% vs 94.4% |

**In short:** first, the data records *sales*, not demand: empty shelves look like "no demand", so I found and corrected likely stock-outs before modelling (they cost an estimated 3.4% of demand). Then: item-level demand at a single store is so random that clever models barely beat a moving average *for that item on that day*. But the same model is far better once forecasts are added up (store, department), and its value shows up in stock decisions, not in forecast scores. For lumpy, spare-parts-like demand, modelling the *uncertainty* correctly matters more than the average forecast.

See [`M5_Inventory_Memo.pdf`](M5_Inventory_Memo.pdf) for the memo to a (hypothetical) Head of Supply Chain.

---

## Why I did each step (and what I chose not to do)

| Step | Why I did it | Alternative I rejected, and why |
|---|---|---|
| Detect stock-outs before anything else | Sales are censored demand: an empty shelf records zero. Training on those zeros biases forecasts down and hides lost sales | Treating every zero as "no demand" under-forecasts and hides lost sales |
| Long zero runs treated as inactive, not lost demand | Shelves are normally refilled within weeks; month-plus gaps are more likely delistings | Counting them as lost sales would wildly overstate the stock-out cost; ignoring them made the model forecast sales for delisted items, which broke the store-level totals in an earlier version |
| Demand classification (ADI / CV²), on clean days | The right method depends on demand shape; 61% zero days breaks most textbook tools | Jumping straight to one model for everything hides where it fails |
| SNAP and event regressions | Explain *why* demand moves; SNAP timing is a staffing and stocking lever | Treating these only as model features gives no business insight |
| Price event study with a control group | Plain regressions gave *positive* elasticities (prices rise on growing items). An event study against same-store controls gives a sensible cut effect | Reporting the first regression would have been a confident wrong answer |
| Rolling-origin backtest, 3 × 28 days | Mimics real use: train on the past, forecast the next 4 weeks | A random train/test split leaks future data and flatters every model |
| Classic intermittent methods (Croston, TSB) as benchmarks | They're the industry baseline for slow movers; a model must beat them to justify itself | Comparing only against a naive forecast makes any model look good |
| One global boosting model with lag ≥ 28 features | Learns across 9,147 series; forecasts all 28 days at once without feeding forecasts back in | Thousands of separate per-item models are slow and overfit sparse items |
| RMSSE / WRMSSE | Scale-free and revenue-weighted, so slow and fast sellers are comparable and big sellers count more | MAPE is undefined on zero-sales days, which are 61% of days |
| Negative-binomial intervals + coverage check | Counts are skewed and over-dispersed; safety stock needs ranges that actually hold | A normal approximation under-covers (91% at a "95%" bound) |
| Hierarchy check | Planners at different levels must see numbers that add up | Separate models per level disagree and confuse users |
| Inventory simulation on real demand | Forecast accuracy is not money; the simulation counts lost margin and holding cost | Stopping at "model X has lower error" never answers the business question |
| Newsvendor critical ratio | Gives the theoretically right service target from margin and holding cost | Picking "95%" by habit ignores the economics |
| Spare-parts analogue, clearly labelled | Shows the method transfers to after-sales parts (e.g. automotive) without pretending to have that data | I don't have real parts data, so I didn't pretend to |

---

## How each number was derived

**0. Stock-outs.**
- For each run of consecutive zero-sale days while the item was on sale, rate = average daily sales over the 56 on-sale days before the run (or the item's overall average if fewer than 14 such days exist).
- Chance of the gap under Poisson demand = e^(−rate × run length). The run is flagged if that's below 0.001.
- Runs of at most 28 days are counted as stock-outs, with missed demand = rate per day. Longer runs are treated as inactive (likely delisted): they get no lost demand and are excluded from training and scoring.
- At each forecast date, an item already in a zero-sales run of at least 28 days that is improbable given its earlier rate is forecast as zero for every method. This uses only data available on that date, as a retailer would know which items are delisted.
- Lost share = missed revenue ÷ (missed + recorded revenue) over the last 2 years: 3.36%.
- The corrected history used for features and baselines = sales, with stock-out days set to the estimated rate. The replay demand uses a Poisson draw of that rate instead.

**1. Demand classes.** Over the last 730 days, for each of 30,490 item-stores, using only clean days (on sale and not flagged):
- ADI = clean days ÷ number of days with a sale.
- CV² = variance ÷ mean² of the non-zero daily sales.
- Smooth: ADI < 1.32 and CV² < 0.49. Erratic: ADI < 1.32 and CV² ≥ 0.49. Intermittent: ADI ≥ 1.32 and CV² < 0.49. Lumpy: ADI ≥ 1.32 and CV² ≥ 0.49.

**2. SNAP uplift.** For each state × category, daily totals over 1,941 days: `log(units) = a + b·SNAP + weekday + year-month + event type`. Uplift = e^b − 1. The 95% CI uses e^(b ± 1.96·SE).

**3. Price event study.**
- Weekly units for the last 3 years. An event is a week-on-week price change of at least 10% after 5 stable weeks, for items selling at least 1 unit a week on average.
- Lift = [log(1 + units) in the event week − the average of the previous 4 weeks] − the same change averaged over all items in that store and week.
- Cuts: 8,281 events, average price change -29%, lift 31.2% (CI 28.1%–34.6%), implied elasticity = lift ÷ Δlog(price) = -0.78.
- Rises: 5,766 events, lift +64%. A price rise can't plausibly *cause* higher sales, so these rises coincide with something else (relaunches, growing items), and I don't report them as an elasticity.

**4. Backtest.** Test windows are the last three 28-day blocks (days 1,858–1,885, 1,886–1,913 and 1,914–1,941). Each model sees only earlier days.
- Boosting is trained on 2 years before each window, using 3M sampled item-days on which the item was on sale. Poisson loss, 800 trees, 127 leaves.
- Features: sales lags of 28–364 days, rolling means of the lag-28 series (7, 28, 90, 180 and 364 days), same-weekday average, days since the last sale, price and price changes, SNAP, calendar and events, store, department and category.
- Scoring uses clean days only (on sale, not flagged as a stock-out), and the scale comes from the corrected history.
- RMSSE = √(MSE over the clean days in the window ÷ mean squared day-to-day change of the series' own history).
- WRMSSE weights each series by its revenue over the 28 days before the window.
- Averages across the 3 windows: boosting 0.8090, TSB 0.8367, moving average 0.8358, seasonal naive 1.0718.

**5. Aggregated accuracy.** Item forecasts are summed to store × department, store and total, and RMSSE is computed on the aggregated series. For example, at store level: boosting 0.441 vs moving average 1.119, which is 61% lower. A flat moving average misses the weekly rhythm, and that rhythm dominates once item noise averages out.

**6. Intervals.**
- Daily demand ~ NegBin(mean = forecast, k), with variance = μ + μ²/k.
- k for each series = Σμ² ÷ Σ[(y − μ)² − μ] over the 90 days before the window, using the model's in-sample fit, clipped to [0.05, 10⁴].
- Coverage = the share of on-sale item-days with actual ≤ the q-quantile. At q = 0.95: NB 0.959, Poisson 0.944, normal (μ + 1.645·σ_residual) 0.917.
- Counts are discrete, so coverage at low quantiles sits above nominal by construction.

**7. Inventory simulation (84 days, 9,147 series).**
- Demand replayed = recorded sales, plus a Poisson draw of the estimated missed demand on likely stock-out days.
- Replaying raw sales with the same policy looks almost identical on fill rate (98.6%) but hides about 1% of lost margin.
- Weekly review, 3-day lead time, lost sales.
- Order-up-to level S = q-quantile of demand over the 10 days of protection (lead time + review). Normal policies: S = M + z·σ·√10. NB policy: a moment-matched NB with mean Σμ and variance Σ(μ + μ²/k).
- Costs: lost sale = 25% of price; holding = 25%/365 of price per unit-day.
- Critical ratio = 0.25 ÷ (0.25 + 0.25/365 × 7) = 0.981.
- Best total cost over 84 days: A $50,935, B $39,394, C $51,468.
- Per store per year: (A − B) × 365/84 ÷ 3 = $16,716.
- Stock needed at 97% fill: A $476,804, B $387,856, C $501,767 (interpolated along each frontier).
- Delivered service = the share of item-weeks with no lost sale.

**8. Spare-parts analogue.** Uses the 1,018 "Lumpy" series among the 3 stores. Lead time 14 days, weekly review, stock-out cost = 3 × price (vehicle off road), holding 25%/yr, critical ratio 0.9984. Cost saving C vs A = 22%; TSB vs A = 3%.

---

## Glossary
- **Censored demand:** recorded sales cap demand when stock runs out; the true demand on those days is unknown.
- **Intermittent / lumpy demand:** sales on few days; lumpy also varies a lot in size when it does sell.
- **SNAP:** the US Supplemental Nutrition Assistance Program; each state pays benefits on fixed days.
- **Elasticity:** % change in units for a 1% change in price.
- **Event study:** compares outcomes just before and after an event against a control group.
- **Backtest:** testing on later data the model never saw. *Rolling origin* means doing this several times.
- **Croston / TSB:** forecasts for intermittent demand that separate *how often* from *how much*.
- **Global model:** one model trained on all series together.
- **RMSSE / WRMSSE:** scaled error, 1.0 = no better than "same as yesterday"; W = revenue-weighted.
- **Negative binomial:** a count distribution with more spread than Poisson.
- **Coverage:** how often reality falls inside the stated range.
- **Bottom-up / top-down / direct:** ways to make forecasts at different levels add up.
- **Order-up-to (S) policy:** each review, order enough to bring stock on hand + on order up to S.
- **Lead time / review period:** order-to-arrival time / time between orders.
- **Fill rate:** share of demand served. **Cycle service level:** share of order cycles with no stock-out.
- **Safety stock:** extra units held beyond expected demand, to absorb uncertainty.
- **Critical ratio (newsvendor):** cost of a lost sale ÷ (lost-sale cost + holding cost). It gives the optimal service level.

## Repository
```
m5_forecasting.ipynb   Part 1: demand anatomy, drivers, backtest, intervals, hierarchy
m5_inventory.ipynb     Part 2: accuracy by level, inventory simulation, spare-parts analogue
*.py                   same code as scripts
M5_Inventory_Memo.pdf  memo + evidence appendix
results/               10 charts and the CSVs behind every number
```

## How to run
1. Download `calendar.csv`, `sales_train_evaluation.csv` and `sell_prices.csv` from Kaggle into `data/`.
2. `pip install -r requirements.txt`
3. Run `m5_forecasting.ipynb` (about 15 minutes, ~5 GB RAM), then `m5_inventory.ipynb` (under 1 minute).

## Limitations
- Flags use the full length of each zero run. For a run that straddles a forecast date, that means a little future information enters the corrected history. Production use should flag runs only with data up to the forecast date.
- Stock-out detection is statistical. A real demand collapse can look like a stock-out, and real inventory records would settle it.
- Forecasting models cover 3 of the 10 stores (one per state) to fit in laptop memory. Drivers and demand shape use all 10.
- Costs (25% margin, 25%/yr holding), lead time and review period are assumptions. The frontier chart lets readers pick their own operating point.
- The simulation assumes lost sales and unlimited supplier capacity, and ignores shelf space, case-pack sizes and perishability.
- The price effects are observational. Walmart chooses when to change prices.
- The spare-parts section uses M5 lumpy items as a stand-in, not real automotive parts data.
