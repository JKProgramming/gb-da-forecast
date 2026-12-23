# GB day-ahead price forecast

A forecast of the 24 hourly prices of the GB morning day-ahead auction (EPEX day-ahead auction 1: 60-minute products, gate closure 09:20 UK time). It is made at 09:10 on the day before delivery, ten minutes before the gate, from open data only, and gives a P10, P50 and P90 for every hour.

EPEX's price history is licensed, so the model is trained and scored on the N2EX hourly price, which NESO publishes openly. N2EX is Nord Pool's GB day-ahead auction: the same delivery hours on the same morning, with a gate 30 minutes later. To run it on EPEX prices instead, see [Using your own prices](#using-your-own-prices).

Walk-forward backtest over the last nine months (22 March 2026 to 22 December 2026, 274 delivery days), retrained every week, with the cut-off at 09:00:

| Model | MAE | vs naive | Bias | Rank | Top/bottom 3 | Spread error | Coverage |
|---|---|---|---|---|---|---|---|
| **`gbm`** (main) | 11.86 | 0.41 | -0.36 | 0.90 | 0.71 | 19.6 | 0.82 |
| `gbm_ratio` | 12.08 | 0.42 | 0.10 | 0.89 | 0.69 | 21.4 | 0.79 |
| `gbm_change` | 12.72 | 0.44 | -0.81 | 0.88 | 0.69 | 20.2 | 0.80 |
| `gbm_level` | 13.70 | 0.48 | -1.87 | 0.90 | 0.70 | 24.4 | 0.84 |
| `lasso` | 14.55 | 0.51 | -1.52 | 0.88 | 0.67 | 26.8 |  |
| `similar_days` | 18.70 | 0.65 | -0.34 | 0.79 | 0.56 | 30.1 |  |
| `naive` | 28.67 | 1.00 | -0.55 | 0.78 | 0.58 | 35.6 |  |

MAE and bias are in GBP/MWh. "vs naive" is MAE divided by the naive model's MAE. The other columns are explained under [Scoring](#scoring). `gbm` is the main model; the three rows under it are its parts and a variant, kept in the table because they test the choice of target.

This table and the analyses below were made with the 09:00 cut-off. At the 09:10 cut-off, which is the default now, the main model scores an MAE of 11.94 on the same 274 days, with no other row moving by more than 0.3 (`gbm_ratio` 12.02, `gbm_change` 12.99, `gbm_level` 13.74, `lasso` 14.56, `similar_days` and `naive` unchanged). Why it moves at all is under [The cut-off](#the-cut-off).

On the last day I worked on the start of the delivery day. The model got five inputs: the last prices of the day before, for the first six hours, and a night trend from them, for the first eight ([The end of the day before](#the-end-of-the-day-before)). And the P50 of the first four hours now takes a quarter from a second model that rolls on from yesterday's last price ([Matched days and the night mix](#matched-days-and-the-night-mix)). With both the main model scores an MAE of 11.51 on the same 274 days at the 09:10 cut-off, against 11.94 before (0.40 of naive, bias -0.55, rank 0.90, coverage 0.82). That is what `daforecast backtest` gives now, and every row is in [docs/results_latest.csv](docs/results_latest.csv). The other tables and charts in this README, and the notebook's outputs, were made before that work went in.

Nine months is a short window. My history starts in January 2024 and each fit uses two years, so every fit has its full 730 days only from January 2026. As a check I started the same backtest a year earlier, on 23 March 2025, with 15 months of training at first. At the 09:10 cut-off, over 638 delivery days:

| Model | MAE | vs naive | Bias | Rank | Top/bottom 3 | Spread error | Coverage |
|---|---|---|---|---|---|---|---|
| **`gbm`** (main) | 9.11 | 0.40 | -1.08 | 0.90 | 0.72 | 14.8 | 0.81 |
| `gbm_ratio` | 9.20 | 0.41 | -0.89 | 0.90 | 0.72 | 15.8 | 0.80 |
| `gbm_change` | 9.70 | 0.43 | -1.26 | 0.89 | 0.70 | 15.5 | 0.79 |
| `gbm_level` | 10.13 | 0.45 | -1.61 | 0.89 | 0.71 | 17.6 | 0.81 |
| `lasso` | 11.37 | 0.50 | -1.75 | 0.88 | 0.68 | 19.5 |  |
| `similar_days` | 14.63 | 0.65 | -2.29 | 0.80 | 0.60 | 22.6 |  |
| `naive` | 22.55 | 1.00 | -0.30 | 0.75 | 0.58 | 26.9 |  |

The extra year was cheaper and calmer: the price averaged GBP 77 against 128 in the last nine months. The main model's error there is 6.97 (39% of naive) against 11.94 (42% of naive) in the nine months, so the nine-month table is the harder test and not the flattering one. The last 274 days of this run are the nine-month backtest exactly. To run it, set `test_start: "2025-03-23"` in `config.yaml`; it takes about 25 to 30 minutes. The scores are saved in [docs/results_21_months.csv](docs/results_21_months.csv) and there is a table by quarter under [The longer test](#the-longer-test).

Two days are missing from the window. NESO's file has no N2EX price for 12 December 2026, so that day has no target and 13 December has no price for the day before.

One optional input takes the main model from 11.86 to 11.05: the results of the capacity auctions that three of the cables hold before 09:00. With the 09:10 cut-off all six cables count, and that gives an MAE of 10.45 against 11.94 with the switch off at 09:10. It needs a free ENTSO-E key and rests on a timing assumption, so it is off by default. See [The cables' own auctions](#the-cables-own-auctions-optional).

![Forecast against actual for the best and the worst week](docs/forecast_weeks.png)

The code is a small Python package, `daforecast`, with a command line and a notebook that walks through it ([notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb), and the same thing as a page to read in a browser, [notebooks/walkthrough.html](notebooks/walkthrough.html)).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # the exact versions I ran
pip install -e . --no-deps

pytest                                 # 110 tests, no internet needed, about twenty seconds
daforecast fetch                       # downloads three years of inputs into data/cache
daforecast backtest                    # trains and scores every model, writes outputs/
daforecast predict --date 2026-12-23   # the forecast for one delivery day
daforecast compare --date 2026-12-23   # after the auction: that forecast against the N2EX price
jupyter lab notebooks/walkthrough.ipynb
```

`backtest`, `predict` and `compare` each print a summary and write their files to `outputs/`. `backtest` then opens its page; `predict` and `compare` open the chart and the page. Add `--no-open` to leave them closed. `compare` needs the result, so before it is published (about 10:00) it stops with one line saying so. The page for a day is one HTML file with nothing loaded from the web: move the pointer over the chart and it shows that hour's numbers.

| Command | Prints | Writes to `outputs/` |
|---|---|---|
| `daforecast backtest` | One line for each retrain, then the scores of every model and what each score means | `backtest.html` (the scores, then every test day with a small hour-by-hour chart of forecast against actual, its day averages and its average miss), three charts, `results.csv`, five more tables and `predictions.parquet` |
| `daforecast predict` | The day in three lines, then P10, P50 and P90 for every hour beside the naive and similar-days cross-checks, the regime, the stack cost and the renewable anomaly | `forecast_<day>.csv`, `.png` and `.html` |
| `daforecast compare` | Every hour's forecast, the actual N2EX price and the miss, then the day in three lines | `compare_<day>.png` and `.html` |

Python 3.10 or newer. I ran it on Python 3.12 on macOS. `pip install -e ".[dev]"` on its own also works and takes the newest versions.

How long things take:

| Step | Time | Why |
|---|---|---|
| `daforecast fetch`, first time | about 15 minutes | The NESO portal allows about one request a second |
| `daforecast fetch`, after that | about a minute | Only the last few days are downloaded |
| `daforecast backtest` | about 12 minutes | 40 weekly retrains of six models |
| `daforecast backtest` with `test_start: "2025-03-23"` | about 25 to 30 minutes | 92 weekly retrains, the longer test |
| `daforecast predict` | about a minute and a quarter | The same refresh, then one retrain |

`predict` is meant to be run at 09:10 UK time on the day before delivery, which is the cut-off. The day-ahead demand forecast is published at 08:45, and without it the command stops and says so. A run started earlier uses what is out by then, and one started later still ignores anything published after 09:10. A run takes about 20 seconds once the data is downloaded (timed on my laptop). The refresh before it adds about a minute (a rehearsal of the whole command on the evening of 22 December took 72 seconds, and 131 seconds with the capacity switch on while the machine was busy with other work; I have not timed it at 09:10 on a live morning), so it should be ready before the 09:20 gate, but ten minutes is not a long time to look at a forecast and place an order. For a past date it rebuilds the forecast that would have been made that morning.

If a source is down or is limiting requests when `predict` refreshes the data, the command prints a warning that names it and carries on with the copy already in `data/cache`. A feed that then does not reach the end of the delivery day gets a second warning. The forecast still needs the morning's demand run and yesterday's auction result, and stops without them. `backtest` and `fetch` fall back in the same way. A first download that fails still stops, because there is nothing to fall back on.

## What it does

1. **Download** the inputs and keep, for every value, the time it is for and the time it was published.
2. **Cut off** at 09:10 UK time on the day before delivery. An input is used only if it was published by then, and the latest run that qualifies wins.
3. **Build features** for each delivery hour: demand and wind forecasts, the position on the gas stack, a renewable anomaly, weather here and next door, yesterday's prices here and next door, what hours like this one cleared at over the last fortnight, and the calendar.
4. **Forecast the neighbours' price** for the delivery day, because that auction has not run yet, and pass it on as one more input.
5. **Train** on the 730 days before the forecast day.
6. **Forecast** the 10th, 50th and 90th percentile of each hourly price.
7. **Score** against the actual prices: error, shape and band.

### The data

Everything is open. The model as shipped needs no key; the one optional input, in the last row, needs a free one.

| Input | Source | Detail |
|---|---|---|
| Day-ahead price (the target) | NESO Data Portal | N2EX hourly price, GBP/MWh |
| National demand forecast | Elexon Insights API, dataset `NDF` | Half-hourly, every run with its publish time |
| Transmission wind forecast | Elexon Insights API, dataset `WINDFOR` | Hourly, every run |
| Embedded wind and solar forecast | NESO Data Portal | Half-hourly, the 06:12 and 07:12 runs |
| Generation by fuel (actual) | Elexon Insights API, dataset `FUELHH` | Nuclear, biomass and hydro, CCGT, interconnectors |
| Gas price | National Gas data portal | System average price per gas day |
| Weather forecasts | Open-Meteo previous-runs API | Temperature, 100 m wind speed, solar radiation, GB and six neighbours |
| Neighbours' day-ahead prices | energy-charts.info (Fraunhofer ISE) | France, Netherlands, Belgium, Germany, Denmark (DK1), Norway (NO2), EUR/MWh |
| Bank holidays | gov.uk | England and Wales |
| Capacity auction results (optional, off by default) | ENTSO-E Transparency Platform, explicit allocations | Price and MW sold per cable, direction and hour, EUR/MW per hour. Needs a free key |

Licences: NESO Open Data Licence, Elexon's open data terms, National Gas open data, Open-Meteo CC BY 4.0, energy-charts CC BY 4.0 (data from Bundesnetzagentur / SMARD.de and ENTSO-E), Open Government Licence, and the ENTSO-E Transparency Platform's terms of use for the optional input. No data is stored in the repo. `daforecast fetch` rebuilds it.

### The cut-off

A delivery day is the CET calendar day, so 23:00 to 23:00 UK time, with 23 or 25 hours on the two clock-change days. The forecast for delivery day D is made at 09:10 UK time on D-1. I moved the cut-off here from 09:00 so that the late cables' capacity results can count (see [The cables' own auctions](#the-cables-own-auctions-optional)). With the capacity switch off, the only change is in the history. Demand runs stamped 09:02 (24 hours) and 09:10 (6 hours) now count, on three delivery days between August 2024 and July 2025, and the lagged inputs of 17 days move with them. None of the 274 test days has any input that changes. The trees are retrained on that slightly different history, though, so the backtest moves a little: the main model's MAE goes from 11.86 to 11.94, bias from -0.36 to -0.52 and coverage from 0.82 to 0.81. Every other table in this README was made with the 09:00 cut-off and I have not re-run it. Treat those numbers as the 09:00 results.

Every published feed carries the publish time of the data behind it in a `pub_*` column. `check_no_leakage` compares those with the cut-off at the end of every build and stops if anything is late. How old each input is at the cut-off:

| Input | Typical age at 09:10 |
|---|---|
| Demand forecast | 25 minutes (the 08:45 run) |
| Embedded wind and solar forecast | 1 to 2 hours (the 07:12 run) |
| Gas price | 2 to 3 hours (the gas day that ended at 05:00) |
| Wind forecast | 2.5 hours |
| Neighbours' day-ahead prices | 20 hours (the result for D-1; the one for D comes out about 12:00, after the GB gate) |
| Actual generation | two days back, because yesterday is not complete at the cut-off |
| Weather forecast | the run issued two days before each hour |
| Auction prices | 23 hours (yesterday's result) |
| Capacity auction results (optional) | 15 to 40 minutes for BritNed, Nemo and Viking, 5 minutes for ElecLink and none for IFA and IFA2, whose results are due exactly at 09:10 |

### The features

57 inputs in seven groups. The lists are `FEATURES` in [features.py](src/daforecast/features.py), `ANOMALY_FEATURES` in [anomaly.py](src/daforecast/anomaly.py), `NIGHT_FEATURES` in [nightpath.py](src/daforecast/nightpath.py) and `NEIGHBOUR_FEATURES` in [neighbours.py](src/daforecast/neighbours.py).

| Group | Inputs |
|---|---|
| GB balance | demand, transmission wind, embedded wind and solar, residual demand, its rank within the day, its change from the day before, wind share |
| Fuel and stack | gas, carbon, clean cost of a reference CCGT, nuclear, must-run and imports from two days back, available CCGT, CCGT needed, utilisation, marginal cost, regime |
| Renewable anomaly | GB, neighbours' and combined anomaly, its range over the day, the evening-peak mean, the midday solar anomaly, "cold and still next door" |
| Weather | GB, French and neighbours' temperature, the neighbours' heating need, their wind and solar load factors |
| GB price history | the same hour 1, 2 and 7 days back, yesterday's mean, minimum and maximum, yesterday's price over fuel cost, what hours with this much residual demand cleared at over the last 14 days (`recent_ratio`, `recent_gap`), and for the first hours of the day the last prices of the day before and the night trend from them (`last_ratio`, `last3_ratio`, `last_gap`, `evening_drop`, `night_anchor`) |
| Neighbours' prices | yesterday's price over fuel cost for the six neighbours together and for France, its daily mean, GB's premium over them, and the forecast of their price for the delivery day with its change from yesterday |
| Calendar | hour, weekday, month, bank holiday, clock-change day |

Residual demand is national demand minus transmission wind. National demand is already net of embedded wind and solar, so those are not subtracted again.

### The stack

Gas only sets the power price when a gas plant is the marginal unit. So the gas price does not go in as a flat input. It goes in through a position on the stack:

```
CCGT needed   = residual demand - nuclear - must-run plant - net imports
utilisation   = CCGT needed / CCGT available
efficiency    = 57% for the first CCGT, falling in a straight line to 45% for the last
marginal cost = (gas + carbon x 0.184) / efficiency + 2
regime        = surplus if utilisation < 0.05, scarcity if > 0.95, otherwise gas
```

Does this mean anything? Over the whole history:

| Regime | Hours | Mean price | Price / clean_ref | Negative-price hours |
|---|---|---|---|---|
| surplus | 5,620 | 53.71 | 0.53 | 434 |
| gas | 19,113 | 97.17 | 0.99 | 12 |
| scarcity | 1,259 | 157.38 | 1.42 | 0 |

Surplus hours clear at about half the cost of a gas plant, gas hours at about the cost, scarcity hours well above it, and almost every negative price is in the surplus regime.

![Price against position on the stack](docs/stack.png)

Through the middle the price follows the stack cost. At the bottom, wind and solar set the price and it falls below any gas cost. At the top it rises faster than the cost of the least efficient plant, because scarcity is priced and not costed. That is why the stack is an input to a model and not the model.

### The renewable anomaly

How windy and sunny an hour is forecast to be, against normal for that month and hour, in standard deviations. It uses load factor (output over installed capacity), because capacity grows every year and MW would drift. Great Britain is 70% of the combined figure and six neighbours are 30%, weighted roughly by cable size. The seasonal norms are fitted on the training window only, each time a model is trained.

### The neighbours

GB is tied to France, Belgium, the Netherlands, Norway and Denmark by almost 9 GW of cable. Germany has no cable to GB yet, but it is the largest market on the continent and is coupled to all five, so it is counted as a sixth neighbour with a small weight. Two things about them go into the model.

**Their weather.** The grid below takes the winter half-year and cuts the hours into thirds by how cold the neighbours are and into thirds by their wind and solar against normal. Each box is the GB price less the usual price for the same GB gas need, so GB's own position on the stack is already taken out.

![What a cold, still continent does to the GB price](docs/neighbours.png)

A cold, still continent adds about GBP 12/MWh to the GB price at the same GB gas need, and a mild, windy one takes about GBP 12 off. The imports show the mechanism: 1.3 GW in the cold, still box against 3.9 GW in the mild, windy one. Nearly all of it happens when GB itself is in surplus (right-hand grid: +24.1 against -28.5). Then the cables decide whether there is a home for the spare power. When GB is on gas its own stack sets the price, and no box moves it by more than GBP 4.

The model gets this through the neighbours' temperature and heating need, their renewable anomaly, and `eu_cold_still`, which is heating need times the renewable shortfall and is zero unless both are true.

**Their price.** The continental auction for the delivery day closes at 11:00 UK time, after the GB gate, so its result cannot be an input. Two things can:

- Yesterday's result, for the six zones together and for France, and how far GB cleared above them.
- A forecast of tomorrow's. [neighbours.py](src/daforecast/neighbours.py) fits a small tree model of the neighbours' price from their wind, solar and temperature forecasts, gas, the calendar and their own recent prices. Over the backtest its error on the neighbours' price is GBP 17.5/MWh, against 26.9 for assuming yesterday's price again. The forecast goes to the GB models as an input.

That second step is a model inside a model, so it is fitted on the training window only. The GB models also have to learn how far to trust it, so the training rows get forecasts made the same way the live one is made: the window is cut into five blocks of days, and each block is forecast by a model trained on the other four. A test checks that changing the neighbours' prices on a day does not change that day's forecast.

How much is there to gain? A run that was handed tomorrow's real continental price, which nobody has at the cut-off, is the ceiling. On a quick test of every third week:

| Inputs | MAE | MAE above GBP 150 |
|---|---|---|
| GB inputs and the neighbours' wind and solar | 13.18 | 18.47 |
| + their temperature, heating need and "cold and still" | 12.97 | 17.82 |
| + yesterday's continental prices | 12.56 | 17.52 |
| + the forecast of tomorrow's (`gbm_ratio` as shipped) | 11.86 | 16.56 |
| Ceiling: tomorrow's real continental price | 9.23 | 12.42 |

Everything about the neighbours together takes 10% off the error, and the ceiling says another 22% is still there. That gap is everything about the continental auction that my weather proxies miss, plus whatever happens between the cut-off and its gate.

### The cables' own auctions (optional)

GB left the EU's coupled day-ahead market in January 2021. Since then, capacity on the cables to France, the Netherlands, Belgium and Denmark has been sold in an auction of its own every morning, before the GB power auctions. What a trader pays for a MW of capacity into GB for an hour is roughly how far they expect GB to clear above the other end in that hour. So the result is the market's own view of the price gap, hour by hour, made the same morning. Norway is different: that cable's capacity is allocated inside the N2EX auction itself, so there is nothing to read beforehand.

`capacity_auctions: true` in `config.yaml` adds these results as inputs of the tree models: the price of capacity into GB and out of GB (averaged over the cables, weighted by the MW each sold), the gap between the two, the share of the MW sold that points out of GB, and the same gap country by country. They come from the ENTSO-E Transparency Platform, which needs a free key: register, ask for API access, and put the key in `.env` as `ENTSOE_TOKEN=...` (see `.env.example`) or in the environment.

**Timing decides which cables count.** By the cables' published rules, BritNed's auction closes at 08:10 UK time, Nemo's closes at 08:30 with results 5 to 10 minutes later, and Viking publishes at 08:55. The French cables close later, ElecLink at about 08:50 and IFA and IFA2 at about 09:00, and their results follow: ElecLink at 09:05 and IFA and IFA2 at 09:10. `capacity_result_time` in `config.yaml` holds the time each cable's result is taken to be public, and a cable is used only if that time is at or before `cutoff_local`. I have now moved the cut-off from 09:00 to 09:10, so all six cables count, IFA and IFA2 exactly at the cut-off. Ten minutes between the cut-off and the 09:20 gate is tight: a run takes about 20 seconds once the data is downloaded; the refresh before it adds about a minute, and then someone has to read it and place an order. The 09:10 posting time of the last two cables comes from their rule books, not from the data, and I am measuring when ENTSO-E really shows them. If they turn up later than that, they were not known at the cut-off and the six-cable result below is too good.

| Inputs | MAE | MAE above GBP 150 | MAE at or below GBP 0 |
|---|---|---|---|
| `gbm` as shipped (switch off) | 11.86 | 14.41 | 19.69 |
| + the BritNed, Nemo and Viking results (switch on, 09:00 cut-off) | 11.05 | 13.81 | 16.52 |
| `gbm` at the 09:10 cut-off (switch off) | 11.94 | 14.67 | 20.09 |
| + all six cables' results (switch on, 09:10 cut-off) | 10.45 | 13.35 | 13.46 |

Same 274 days, same walk-forward. With three cables the error falls by 7%. As in [Pricing parts of the day differently](#pricing-parts-of-the-day-differently), the test weeks are in three thirds, every third week each. I chose the capacity inputs on last winter and on the first two thirds, where the fall is 0.88 and 0.68. Then I ran them once on the last third: 0.85. That third has judged other ideas as well, so it is a held-back check rather than untouched data, but nothing about these inputs was picked on it. With the switch off and `cutoff_local: "09:00"` in `config.yaml` the package gives exactly the forecasts behind every other number in this README.

The French results add more. On the 240 days I used for choosing, all six cables took 1.04 off the error against 0.63 for the three early ones, so I moved the cut-off to 09:10 to get them. That is the last row of the table: 10.45 against 11.05 for three cables at 09:00 and 11.94 with the switch off at 09:10. Like for like at 09:10 the fall is 1.50 and the forecast is better on 71% of the days. By thirds the fall is 1.22, 1.24 and 2.04. The 2.04 is on the last third, which had already judged the three-cable version, so it is a held-back check and not untouched data.

Three things to know before switching it on:

- **The feed is compressed.** ENTSO-E leaves an hour out when its MW and price are the same as the hour before, so the gaps have to be filled forward. Read as blanks, they lose 16% of the import hours and 44% of the export hours. [entsoe.py](src/daforecast/data/entsoe.py) fills them and a test checks it.
- **The posting time is taken on trust.** The history carries no publication time, so the backtest assumes each result was on ENTSO-E by the time in `capacity_result_time`. ENTSO-E may show a result later than the cable's own site does. That, and the key, are why the switch is off by default.
- **Run `predict` at 09:10 when it is on.** Before that the results of IFA and IFA2 are not out, and before 08:55 Viking's is not either. The forecast still runs on the cables that are there, and a warning says how many are missing.

### A second kind of tree (optional)

Extra-Trees is a forest of trees that split at random thresholds. I fit one pooled model to the price over fuel cost, on the same inputs and the same training rows as the boosted trees, and `extra_trees_weight: 0.25` in `config.yaml` mixes it into the main forecast: 75% of the boosted mean and 25% of the forest. P10 and P90 move by the same amount as P50, so the band keeps its width.

It is off by default (`extra_trees_weight: 0.0`). I tried it after the other analyses were done, so every analysis in this README describes the model without it. With it off nothing is fitted and nothing changes.

I scored two weights, 0.25 and 0.5, and tuned neither. The first two checks below use the 09:00 cut-off, which is why their errors are lower than the 09:10 figure after them. On the 240 days I used for choosing, only 0.25 passed the mark: the all-hours error fell by 0.186 (from 10.54 to 10.35, paired-by-day t of -2.58). At 0.5 it fell by 0.20 with a t of -1.39. I then ran 0.25 once on the last third of the test weeks, 90 days: 11.80 to 11.52, a fall of 0.279, better on 59% of days. That third has judged other ideas as well, so it is a held-back check and not untouched data. It is the fairer of the two.

On the full 274-day backtest at the 09:10 cut-off, `gbm` goes from 11.94 to 11.64, a fall of 0.30 (paired-by-day t of -4.09, better on 62% of the days). Those 274 days include the ones I chose on. The error was lower in nine of the ten months and higher in May, by 0.29. Bias is a little worse (-0.55 against -0.52).

With the switch on, the backtest also reports `extra_trees` and calls the plain mean of the two boosted models `gbm_boosted`. I tested it with the capacity switch off only. One fit of the forest took 4.6 seconds on my Mac, so a backtest, which refits every week, takes about three minutes longer. I rehearsed `predict` with the switch on for one day: it ran without warnings, the P50 moved by at most 1.32 GBP/MWh in any hour and the band kept its width.

The caveat: the gain is small, about 2%. It was one of nine ideas I tested on the 240 days in the same round, and on the first of the three samples there it did nothing (+0.004), so some of the gain may be luck. A different weight, or a different set of weeks, could give a different answer.

### Recent pricing

The stack says what a gas plant costs. It does not say how far below that cost a windy Sunday afternoon clears, and that discount moves. Over the last two years, daytime hours (07:00 to 15:00) on weekends and holidays cleared at anything from 55% to 86% of what the same hours cleared at on working days, both measured against fuel cost, depending on the quarter. A model trained on two years of days learns something near the average.

So two inputs ask what the market has been paying lately for an hour like this one:

```
reference     = the hours of the 14 delivery days before this one
                (only days of the same kind, working day or not, when that leaves 48 hours or more)
closest       = the 12 reference hours nearest to this hour in residual demand
recent_ratio  = the median of price / clean_ref over those 12
recent_gap    = how far this hour's residual demand sits outside the range the reference covers, in MW
                (above zero: tighter than anything in the fortnight. Below zero: looser. Otherwise zero)
```

It is the similar-days idea at the scale of one hour and one fortnight, given to the trees as an input. Used as a forecast on its own it scores an MAE of 20.4 over the test window, between naive (28.7) and similar days (18.7); its value is as one more thing for the trees to weigh. 7% of test hours sit outside their fortnight's range. Every price it reads is from an earlier delivery day, whose auction ran at least 23 hours before the cut-off, and a test checks that changing a day's own prices leaves its inputs as they were.

On the full backtest the two inputs took the main model's error from 12.32 to 11.86, and the model with them is the closer of the two on 63% of the 274 days. Take the two names out of `FEATURES` to get the model without them. The places where that model leaned most, before and now:

| Hours | Count | Lean before | Lean now | MAE before | MAE now |
|---|---|---|---|---|---|
| Surplus regime, 07:00 to 15:00 | 633 | +9.0 | +8.8 | 20.6 | 19.4 |
| Saturdays | 912 | +9.0 | +8.3 | 15.8 | 15.3 |
| Residual demand in the top 5% of the last 14 days | 396 | -13.5 | -10.6 | 21.0 | 19.5 |
| Scarcity regime | 446 | -14.9 | -12.1 | 25.0 | 23.3 |

Lean is the mean of forecast minus actual, GBP/MWh. Every group is defined by something known at the cut-off. The error fell in all four. The lean fell by about a fifth where the system is tight, and hardly at all in daytime surplus hours and on Saturdays: the model is still GBP 8 to 9 too high there.

### The end of the day before

The delivery day runs from 23:00 to 23:00 UK time. Its first hour starts when the last hour of the day before ends, and that day's auction cleared the morning before the cut-off, so its prices are known. Until the last day of this work the model did not look at them. For the 23:00 hour it had the price of 23:00 a full day earlier, and yesterday's mean, minimum and maximum. Over 982 nights the 23:00 price has a correlation of 0.95 with the hour before it and 0.71 with the same hour a day earlier.

I found the gap from a miss. Delivery on 24 December 2026 was a very windy day after a day at GBP 120 to 150/MWh. The day before ended at GBP 40, the forecast for the next hour was 100, and it cleared at 17.

```
last hour     = the final hour of the day before (22:00 to 23:00 UK), cleared in yesterday's auction

for the first 6 hours of the delivery day (last_price_hours):
    last_ratio    = price of the last hour / its clean_ref
    last3_ratio   = the same for the final three hours taken together
    last_gap      = last_ratio - ratio_lag_1d        (where the day before ended against this hour a day back)
    evening_drop  = (price four hours before the day starts - price of the last hour) / clean_ref

for the first 8 hours (night_path_hours), the night trend:
    wind band     = (transmission + embedded wind forecast) / demand forecast for the hour,
                    in four bands: under 40%, 40 to 70%, 70 to 90%, above 90%
    usual move    = the median of (price - price of the last hour) for that band and hour of the night,
                    over the training window only (a band seen on under 20 nights takes the move of all bands)
    night_anchor  = (price of the last hour + usual move) / clean_ref
```

On a windy night the price keeps falling from where the evening ended, and by more the windier it is. The usual move over the 730 days before 24 December 2026, in GBP/MWh from the last hour of the day before:

| Wind share of demand | 23:00 | 01:00 | 03:00 | 05:00 |
|---|---|---|---|---|
| under 40% | -2.5 | -8.2 | -12.2 | -6.6 |
| 40 to 70% | -2.4 | -7.5 | -10.6 | -1.9 |
| 70 to 90% | -6.6 | -10.7 | -13.8 | -9.7 |
| above 90% | -11.0 | -18.0 | -26.1 | -17.3 |

The table is fitted, so [`fitted_inputs`](src/daforecast/backtest.py) makes it from the training window only, with the seasonal norms and the neighbours' forecast. The four last-price inputs are plain look-backs, and their publish time is audited against the cut-off like every other feed.

**Why only the first hours.** Given to every hour of the day, the last prices passed the mark on the 240 choosing days (10.54 to 10.32, t = -1.7) and then failed the held-back check (11.80 to 11.86): the night improved and midday got worse. So they are filled for the first six hours and left empty after that.

**How it was tested.** The same pass mark as the other last-day ideas: the error must fall with a paired-by-day t of -1.5 or lower. The trial runs are at the 09:00 cut-off and the package runs at 09:10.

| Test | Days | Before | After | t |
|---|---|---|---|---|
| Last prices for the first six hours, trial runs | the 240 choosing days | 10.54 | 10.27 | -3.5, better in all three samples |
| The same, package code | 252 days from 23 March to 29 November 2025 | 7.05 | 6.94 | -2.9 |
| The night trend on top, package code | the same 252 days | 6.94 | 6.86 | -2.3 |
| Last prices for every hour plus the night trend, trial runs | the 240 choosing days | 10.54 | 10.15 | -2.7, better in all three samples |
| The same | the last third (90 days) | 11.80 | 11.45 | -2.1 |
| Both as built in, package code | the nine-month backtest, 274 days | 11.94 | 11.61 | -3.6, better on 59% of the days |

The 252 days of 2025 are the cleanest test here. They come before the first choosing day and I had not used them to choose anything. I used them for the six-hour version because the held-back days had already judged the every-hour version. The nine-month backtest contains the choosing days and the last third, so its gain is partly on days that helped pick the idea. Nearly all of it comes from the last prices: with those alone it scores 11.59, and the night trend leaves the nine months level (t = +0.3).

The gain is at night. On the 2025 days the error in the hours from 23:00 to 06:59 went from 6.26 without either to 5.84 with the last prices and 5.77 with the night trend as well. The night trend is the weaker of the two. In those hours its own share is inside noise (t = -1.1 on the 2025 days, -1.3 on the nine months). It stays in because it passed the mark on all hours, in the trial runs and on the 2025 days, and it does no harm.

**What it does not fix.** For 24 December (run after the result, from inputs as they stood at the cut-off, and one day only) the forecast for the 23:00 hour went from 100 to 70, against a result of 17, and the average miss over the first six hours from 68 to 35. The trees shrink a step that large: the night trend's own figure for 23:00 was 29. From 05:00 to 13:00 the forecast is still GBP 33 to 47 too high. Nothing known at the cut-off pointed down for that morning: residual demand was no lower than on the day before, and the day before had cleared at about the cost of gas.

### Matched days and the night mix

The five inputs above tell the trees where yesterday ended, and the trees still shrink a large step. So the first hours also take a share of a plainer forecast that starts from yesterday's last price outright. `matched_days` finds past days that looked like this one and rolls their price profile on from that last price:

```
for each delivery day, two hourly curves from the cut-off inputs:
    wind share   = (transmission + embedded wind forecast) / demand forecast
    solar share  = embedded solar forecast / demand forecast
and one number: the last price of the day before over its fuel cost

distance to a past day = for each curve, the gap in its day average + the gap in its shape (curve minus its average),
                         plus the gap in the last price; every part is scaled so that each counts about the same
matched days   = the 10 closest days in the training window
profile        = the median of what they cleared at over their own fuel cost, hour by hour
step           = this day's last price - the matched days' median last price          (both over fuel cost)
matched price  = (profile + step x exp(-(hours into the day + 1) / 4)) x clean_ref
```

The step is what makes the day start next to where yesterday ended. Over 1,072 nights the 23:00 price was within GBP 10 of the hour before it on 73% of nights and within GBP 20 on 91%.

On its own it is not as good as the trees: 15.45 against 11.61 on the nine-month backtest (18.70 for `similar_days`). What it adds is the start of the day. **The night mix** puts a quarter of it into the P50 of the first four hours of each delivery day (`night_mix_weight`, `night_mix_hours`), and moves P10 and P90 by the same amount. I fixed those two numbers on the nine-month days and then checked them once on the 252 days of 2025 that had not chosen anything:

| Days | Trees alone | With the night mix | t | First four hours |
|---|---|---|---|---|
| 252 days, 23 March to 29 November 2025 | 6.86 | 6.81 | -3.4, better on 61% of the days | 5.19 to 4.89 |
| The nine-month backtest, 274 days | 11.61 | 11.51 | -4.6, better on 60% of the days | 8.11 to 7.50 |

The gain is small. A larger share does not hold: at night the matched days alone are a little worse than the trees, so past about a third the mix starts to cost. In the backtest table the main forecast with the mix is `gbm` and the trees without it are `gbm_trees`.

**What the days are matched on.** I started from a third curve, planned inertia: the gas, nuclear and must-run plant expected to run, each times a constant, which is flat while gas sits at its floor and moves as gas comes on and off. It made the matched days a little better on their own and made no difference to the mix, so it is left out. So did the choice between the other curves. Nearly all of the gain is the roll from the last price:

| Matched on, with the last price | Matched days alone, 2025 days | Mix, 2025 days | Matched days alone, nine months | Mix, nine months |
|---|---|---|---|---|
| Wind share and solar share (as built) | 9.71 | 6.814 | 15.45 | 11.487 |
| The same and planned inertia | 9.55 | 6.816 | 15.08 | 11.488 |
| Planned inertia only | 11.16 | 6.819 | 16.68 | 11.466 |
| Wind share only | 10.95 | 6.819 | 17.11 | 11.482 |

The trees alone score 6.863 and 11.587 on those two sets (the nine-month runs here are on the trees before the night trend went in). With inertia against without, the mix differs by 0.002 on both (t = +0.3 and +0.2).

**Picking the best model for each hour.** I also tried letting each hour of the day, or each four-hour block, take whichever forecast had the lowest error so far: the main model, its two parts, the matched days or a mix. Chosen with hindsight on the nine months that gives 11.31 against 11.48 for the main model on the same 270 days. Chosen each week from the earlier weeks only, which is the version that could be run live, it gives 11.51 to 11.95, worse than the main model every way I cut it. The main model is best or level in nearly every hour, so which model wins an hour is mostly chance and does not repeat. I left it out.

**For 24 December** (run after the result, from inputs as they stood at the cut-off, one day): the matched days gave 25, 33, 31 and 22 for the four hours from 23:00, against results of 17, 22, 17 and 15, where the trees gave 70, 59, 54 and 43. With a quarter of it mixed in, the forecast for those hours is 59, 52, 48 and 38, and the average miss over the day goes from 29.1 to 27.9. That is closer and still far too high. A larger share would have helped on this day and costs on the others.

### The target

The tree models do not learn the price. They learn the price divided by `clean_ref`, the clean cost of a 50% efficient CCGT, and multiply back afterwards. When gas doubles, the target barely moves, so the trees never have to predict a price level they have not seen. Gas went from about GBP 29/MWh in 2024 to GBP 49 in 2026, so this matters here.

That fixes gas but not scarcity. Trees cannot forecast a ratio above anything in their training window, and on the second day of a price spike a model of the level stays far too low. So a second model learns the change in that ratio from the same hour yesterday. It can follow the market to a level it has never seen, but it is noisier on ordinary days. The main forecast, `gbm`, is the mean of the two. In the backtest the ratio model scores an MAE of 12.08, the change model 12.72 and their mean 11.86. The mean also finds more of the day's cheapest and dearest hours (0.71 against 0.69). The same trees on the raw price score 13.70.

### The models

| Model | What it is | Why it is there |
|---|---|---|
| `naive` | The same hour yesterday. For Saturday, Sunday and Monday, the same hour a week ago | The number any model has to beat |
| `similar_days` | The 15 past days most like the forecast day in gas need and renewable output by four-hour block, gas cost, and working day or not. Each hour is the median of what those days cleared at over their own stack cost, times the stack cost at tomorrow's position | The cross-check a trader does by eye, with nothing fitted. It is printed beside every live forecast |
| `matched_days` | The 10 past days closest in the hourly shape and level of wind share and solar share, and in the last price of the day before. Each hour is the median of what they cleared at over their own fuel cost, rolled on from the last price of the day before | A second cross-check, and the source of the night mix |
| `lasso` | One Lasso regression per hour of the day | A benchmark with coefficients you can read. If trees cannot beat it, they are not worth the complexity |
| `gbm_ratio` | LightGBM with a quantile loss, fitted three times (P10, P50, P90), one model across all hours, on price over fuel cost | First half of the main model |
| `gbm_change` | The same trees on the change in that ratio from yesterday | Second half of the main model |
| `gbm_trees` | The mean of `gbm_ratio` and `gbm_change` | The main model before the night mix |
| `gbm` | `gbm_trees`, with a quarter of `matched_days` mixed into the P50 of the first four hours of each delivery day | **The main model** |
| `gbm_level` | The same trees on the raw price | Tests the ratio target |

The number of trees is set by early stopping on the newest 60 days of each training window, then the model is refitted on the whole window.

The table is for the default setting. With `night_mix_weight: 0` there is no mix and the trees themselves are `gbm`. With `extra_trees_weight` above 0, `gbm_trees` becomes 75% of the mean above plus 25% of an Extra-Trees forest, the plain mean is reported as `gbm_boosted`, and the forest as `extra_trees`. See [A second kind of tree](#a-second-kind-of-tree-optional).

**The band.** Quantile trees are too confident on days they have not seen. Each fit therefore also measures, on those same 60 held-back days, how far both ends of the band have to move out for 80% of the prices to fall inside, and moves P10 down and P90 up by that one amount. Over the backtest 82% of prices fell inside the main model's band, against a target of 80%: 10% below P10 and 8% above P90. Before the widening it was 75%.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Target | N2EX hourly day-ahead price, as a stand-in for the EPEX 60-minute auction | EPEX history is licensed. N2EX is the open auction for the same hours, 30 minutes later. One config line switches to a file of EPEX prices |
| Cut-off | 09:10 UK time on D-1 | 10 minutes before the gate, and 25 minutes after the 08:45 demand forecast. It was 09:00 at first. It lets all six cables' capacity results in, but ten minutes is tight for a run and an order. Every input is checked against it |
| Main feature | Residual demand turned into a position on the gas stack, with price over fuel cost as the target | This is how the market clears: demand net of renewables decides which plant is marginal, and gas decides what that plant costs |
| Neighbours | Their weather, yesterday's prices and a forecast of tomorrow's | GB prices are tied to the continent through the cables, and the continental result is not known at the GB gate. Together these were the largest gain of anything I tried |
| Recent pricing | What hours with the same residual demand cleared at over the last 14 days, as an input | The discount in surplus hours and the premium in tight ones drift from month to month, and two years of training averages over that. It was the one idea that held up out of those I tried for pricing parts of the day differently |
| The end of the day before | The last prices of the day before and a night trend from them, for the first hours of the delivery day only | The day starts one hour after the last price already known, and the same hour yesterday is a full day away. Given to every hour the last prices made midday worse on the held-back check |
| Night mix | A quarter of the matched days in the P50 of the first four hours | The matched days start next to yesterday's last price and the trees shrink a large step. A bigger share, an inertia curve in the match, or picking the best model hour by hour, did not hold up |
| Capacity auctions | An optional switch, off by default | The results of three cables' morning auctions take the error from 11.86 to 11.05 (all six at 09:10: 10.45 against 11.94), but they need a key, and I have not proven that ENTSO-E shows them by the time in `capacity_result_time` every day |
| Second kind of tree | An optional switch, off by default: 25% Extra-Trees in the main forecast | It lowered the error on the 240 days I chose on and on a held-back check, by about 2%. I tried it after the other analyses were done, and every other number here is without it |
| Model | Gradient-boosted trees, quantile loss, two targets averaged | The price behaves differently in surplus, gas and scarcity hours. Trees pick that up, cope with gaps in the inputs, and give a band. The second target is there for spike days |
| Benchmarks | Naive, similar days, and a per-hour Lasso | Naive is the honest floor. Similar days is what a desk does without a model. Lasso shows what the non-linear model adds |
| Validation | Walk-forward: 730-day rolling window, retrain every week, last nine months as the test. A 21-month run is the check on that window | It is how the model would be run live. Nothing from the future can reach a fit |
| Scoring | MAE, then shape, spread and band | The shape of the day matters as well as its level: which hours are cheap and which are dear. MAE alone would miss that |

## Results

### Scoring

| Column | Meaning |
|---|---|
| MAE | Mean absolute error of P50, GBP/MWh |
| vs naive | MAE divided by naive MAE. Under 1 beats naive |
| Bias | Mean of forecast minus actual |
| Rank | Spearman rank correlation of the 24 forecast hours with the 24 actual hours, averaged over days |
| Top/bottom 3 | Share of the three cheapest and three dearest hours of each day that the forecast found |
| Spread error | Error in the day's maximum minus minimum |
| Coverage | Share of prices inside P10 to P90. An honest band scores 0.80 |

### The longer test

The main model over the 638 days from 23 March 2025, at the 09:10 cut-off, by quarter:

| Quarter | Days | MAE | Naive MAE | vs naive | Mean price |
|---|---|---|---|---|---|
| Jan to Mar 2025 | 9 | 8.8 | 21.2 | 0.42 | 82 |
| Apr to Jun 2025 | 91 | 7.8 | 18.3 | 0.42 | 72 |
| Jul to Sep 2025 | 92 | 6.2 | 18.1 | 0.34 | 73 |
| Oct to Dec 2025 | 92 | 6.3 | 18.0 | 0.35 | 74 |
| Jan to Mar 2026 | 90 | 7.9 | 20.9 | 0.38 | 90 |
| Apr to Jun 2026 | 91 | 9.7 | 19.3 | 0.50 | 96 |
| Jul to Sep 2026 | 92 | 11.1 | 26.6 | 0.42 | 123 |
| Oct to Dec 2026 | 81 | 15.5 | 38.7 | 0.40 | 175 |

The error in pounds follows the price level. Against the naive forecast it stays between 0.34 and 0.50, and the band holds 81% of prices over the whole window. The first day is 52 weeks before the nine months begin, so the weekly retrains fall on the same days in both runs.

Everything else in this section is on the last nine months, at the 09:00 cut-off.

### By hour

![Mean absolute error by hour](docs/mae_by_hour.png)

### By price level

| Actual price, GBP/MWh | `gbm` | `gbm_ratio` | `gbm_level` | `lasso` | `similar_days` | `naive` | Hours |
|---|---|---|---|---|---|---|---|
| below 0 | 19.69 | 19.80 | 21.31 | 23.66 | 58.41 | 69.28 | 108 |
| 0 to 150 | 10.52 | 10.70 | 11.60 | 12.97 | 15.56 | 25.84 | 4,464 |
| above 150 | 14.41 | 14.73 | 17.96 | 17.56 | 23.56 | 32.77 | 2,004 |

Every fitted model misses negative prices by about the same amount (GBP 20 to 24); naive and similar days are far worse there. The ratio target earns its place above GBP 150, where the same trees on the raw price are GBP 3.2 worse.

### What the model uses

![Feature importance](docs/feature_importance.png)

From one fit of the ratio model on the newest training window. Yesterday's price over fuel cost, the forecast of the neighbours' price, the rank of residual demand within the day and residual demand carry 51% of the gain between them. Recent pricing is fifth with 6%. Carbon carries none, because it is a constant until you supply prices.

### The five worst days

| Delivery day | MAE | Actual mean | Forecast mean | Actual max | Forecast max | Actual min | Forecast min |
|---|---|---|---|---|---|---|---|
| 3 Dec 2026 (Thu) | 129.5 | 355.1 | 225.6 | 621.1 | 289.0 | 183.0 | 170.7 |
| 24 Oct 2026 (Sat) | 67.4 | 31.1 | 98.5 | 86.2 | 172.2 | 8.3 | 24.1 |
| 24 Jun 2026 (Wed) | 42.2 | 159.1 | 117.8 | 420.1 | 190.4 | 85.0 | 86.7 |
| 5 Dec 2026 (Sat) | 41.6 | 197.5 | 239.1 | 264.3 | 359.6 | 147.5 | 181.2 |
| 7 Dec 2026 (Mon) | 31.2 | 251.8 | 223.6 | 369.0 | 290.2 | 170.1 | 172.6 |

The five days are of two kinds.

**Price spikes and the days after them (3, 5 and 7 December, 24 June).** On 3 December the GB wind forecast was 5 GW, down from 18 GW two days earlier, the continent was cold and still, and 14 hours were in the scarcity regime. The price averaged GBP 355 and reached GBP 621. The model saw a tight day: it raised its forecast to 226 and its P90 as far as 416. 19 of the 24 hours still cleared above P90. The continental auction spiked on the same day, so its result for the day before gave no warning. On 4 December the change model followed the market up and the main model's error was GBP 23, against 69 for the ratio model on its own. On 5 December the price fell back by GBP 114 and the change model came down too slowly (GBP 42 against 21 for the ratio model). That is the cost of the repair. On 7 December the price went up again, to GBP 369, with 8 hours in scarcity, and the forecast stopped at 290. 24 June is the summer version: a hot, still evening with the price at GBP 420 at 19:00 against a forecast of 190.

**The first day of a collapse (24 October).** A Saturday with 17 GW of wind forecast and every hour in surplus. The price fell from GBP 159 to 31 and the forecast came down only as far as 99. In surplus the price depends on how much spare power the neighbours will take, which a stack of gas plants does not describe. Recent pricing cannot help on the first day: the hours it matched in the fortnight before had cleared at GBP 122 on average. 19 September, the sixth worst day, is another Saturday of the same kind.

### Where it does worse

I asked where the main model's error sits, in two ways. All 6,576 test hours, MAE 11.86.

**What changed after the cut-off.** None of these can be an input. They show what the remaining error is made of.

| The 10% of hours with the largest... | More than | Error in those hours | Error in the rest | Share of all error |
|---|---|---|---|---|
| The neighbours' price against my forecast of it | GBP 36/MWh | 25.6 | 10.3 | 22% |
| Gas burn on the day against the gas need worked out at the cut-off | 6.2 GW | 13.0 | 11.7 | 11% |
| Wind re-forecast after the cut-off | 1.6 GW | 12.2 | 11.8 | 10% |
| Demand re-forecast after the cut-off | 1.1 GW | 12.1 | 11.8 | 10% |
| Net imports on the day against two days before | 6.3 GW | 11.2 | 11.9 | 9% |
| Nuclear on the day against two days before | 0.5 GW | 10.8 | 11.9 | 9% |

One thing matters: the continental auction. The tenth of hours where it surprised most hold 22% of all the error. GB's own news after the cut-off does not mark worse hours: not the later demand and wind runs, and not nuclear or the cables moving since the day the stack was built from.

**What was known at the cut-off.**

| The 10% of hours with the largest... | More than | Error in those hours | Error in the rest | Share of all error |
|---|---|---|---|---|
| GB wind and solar far from normal | 1.5 standard deviations | 19.4 | 11.0 | 16% |
| Forecast of the neighbours' price far from yesterday's | GBP 49/MWh | 18.8 | 11.1 | 16% |
| Cold and still next door | top tenth | 18.0 | 11.2 | 15% |
| A wide price range yesterday | GBP 139/MWh | 17.4 | 11.2 | 15% |
| Gas need far from the same hour yesterday | 11.1 GW | 15.2 | 11.5 | 13% |
| Wind forecast revised since the day before | 1.7 GW | 13.1 | 11.9 | 11% |
| Imports moving (two against three days back) | 5.7 GW | 11.0 | 11.9 | 9% |
| Nuclear moving (two against three days back) | 0.3 GW | 10.8 | 12.0 | 9% |

The model is worse when wind and solar are far from normal, when the continent is cold and still or its price is forecast to move a long way, and on the day after a volatile day. All of these are already inputs. A second model fitted to the main model's signed error from this list explains none of it (cross-validated R2 -0.06), against 0.20 for the list of surprises above. So these hours are harder, not mis-modelled: the price simply moves more there. Changes in nuclear and in the cable flows between two and three days back do not mark worse hours at all.

**By regime and by price.**

| Hours | Count | MAE | Bias |
|---|---|---|---|
| Gas regime | 4,569 | 8.8 | -0.4 |
| Surplus regime | 1,561 | 17.5 | +3.2 |
| Scarcity regime | 446 | 23.3 | -12.1 |
| Price cleared at GBP 50 or less | 487 | 25.2 | +20.9 |
| Price cleared above GBP 250 | 160 | 48.8 | -40.7 |

The regime is known at the cut-off, so the first three rows are leans the model really has: it is GBP 12 too low in scarcity hours. The last two rows are grouped by the price that came out, and any forecast looks too high at the bottom and too low at the top when it is cut that way. Read them as where the error sits: those two groups are 10% of the hours and 26% of the error. By time of day the error is highest between 07:00 and 19:00 (GBP 13.2 to 13.6) and lowest between 23:00 and 03:00 (9.3). Weekends and holidays are a little worse than working days (13.1 against 11.3).

### An outside yardstick

[OpenWindCast](https://openwindcast.com) publishes a GB day-ahead price forecast every day and keeps a public record of each one. The record starts on 23 November 2026, so the overlap is short: 28 delivery days to 22 December 2026. Scored against the same N2EX prices on those days:

| Forecast | MAE, GBP/MWh |
|---|---|
| OpenWindCast | 17.2 |
| `gbm` (this repo) | 18.5 |
| `naive` | 30.7 |

Theirs is the better forecast on this window. Mine was closer on 13 of the 28 days. The whole gap is three days of the December price spike (3, 5 and 8 December): on the other 25 days mine scores 12.8 against their 12.9. Two cautions. 28 days in one volatile month is a small sample. And their stated cut-off is the continental gate at 12:00 CET, two hours after mine. Their forecasts are licensed CC BY-NC 4.0, so only these summary numbers are quoted and none of their data is in the repo.

## What I tested and left out

Each idea was tried on a quick test before it went in: every third week of the test window (94 days), on the ratio trees unless it says otherwise. MAE in GBP/MWh. The rows on the neighbours and on recent pricing were run again on the final model. The others are against the model as it stood when the idea was tried, so their "before" numbers differ.

| Idea | Before | After | Outcome |
|---|---|---|---|
| Change in residual demand from the same hour yesterday | 14.33 | 13.91 | Kept. It helps on the first day of a wind event |
| The neighbours' temperature, heating need and "cold and still" | 13.18 | 12.97 | Kept. Above GBP 150/MWh the error falls from 18.5 to 17.8 |
| Yesterday's continental prices | 12.97 | 12.56 | Kept |
| A forecast of tomorrow's continental price | 12.56 | 11.86 | Kept |
| A second tree model on the change from yesterday, averaged with the first (full backtest) | 12.08 | 11.86 | Kept. Lower error and better shape. 4 December falls from GBP 69 to 23 |
| Recent pricing: what hours with the same residual demand cleared at over the last 14 days (main model) | 12.51 | 12.01 | Kept. The section below has the other ideas it was tried against |
| Similar days blended in at 15% | 12.51 | 12.51 | Left out of the forecast: the error did not change. Printed beside it as a cross-check |
| The similar-days forecast as an input to the trees | 13.71 | 13.53 | Left out. The P10 to P90 band got worse |
| The change model anchored on the naive forecast's day, not always yesterday | 14.43 | 15.88 | Left out |
| Week-average of price over fuel cost | 13.91 | 13.82 | Left out. Too small to trust |
| Moving P10 and P90 out by separate amounts (full backtest) | 19% below P10, 6% above P90 | 10% and 8% with one amount for both | Replaced. Each side's move rested on a few days in one tail, and it pushed the whole band up |
| Real carbon prices, from a licensed file that is not in the repo | 13.91 | 13.27 | Optional input. On the full backtest the final main model goes from 11.86 to 11.76. Before recent pricing went in it was 12.32 to 11.97: part of what real carbon bought was a drift that recent pricing now follows |
| GB month-ahead power futures, licensed | 13.91 | 13.25 | Left out, because the data cannot be shared. French and Nordic futures added nothing more |
| Ceiling: the day's real nuclear and must-run output known at the cut-off | 12.51 | 12.15 | Not possible. It is the most that outage news for those plants could add: about 3% |
| Ceiling: the day's real cable flows known at the cut-off | 12.51 | 12.42 | Not possible. The flows add almost nothing once the neighbours' price is in |
| Ceiling: tomorrow's real continental price known at the cut-off, in place of my forecast of it | 11.86 | 9.23 | Not possible. It shows where the remaining error is |

**Later ideas, on the final model.** These were tried after the model was settled, so they share one "before": the final model on the three samples of the next section, 240 days in all (last winter and two separate thirds of the test weeks). They need open Elexon series that the package does not download: cash-out prices, metered wind and NESO's indicated imbalance.

| Idea | Before | After | Outcome |
|---|---|---|---|
| Cash-out prices as an anchor: the system price in long and in short half hours over the last three days, over fuel cost | 10.54 | 10.51 to 10.65 | Left out. Four versions, none better than noise. Used on its own as the day's level, the long and short blend misses the daily mean by GBP 24.7 over the 274 test days (the model: 7.9) |
| Expected wind turn-down: the usual gap between forecast and metered wind at this level of wind, added back to gas need in the stack | 10.54 | 10.50 to 10.55 | Left out. It is close to a function of the wind forecast, which the model already has |
| Ceiling: the day's real gap between forecast and metered wind known at the cut-off | 10.54 | 10.38 | Not possible. About 1.5%, nearly all of it in one of the three samples |
| Fuel shares: nuclear, must-run, imports, gas, solar and renewables as a percentage of demand, expected and as metered two days back | 10.54 | 10.50 to 10.51 | Left out. The megawatts already say it |
| Demand, and the wind, gas and renewable shares, against their seasonal average for the hour | 10.54 | 10.41 | Left out. The nearest miss: better in all three samples (t = -1.9). On the last third of the test weeks, kept back until then, it was 0.02 worse. Over all 330 days: -0.09 (t = -1.4). In megawatts, or against the last 28 days, it did less |
| NESO's indicated imbalance, the latest run published before the cut-off | 10.54 | 10.56 | Left out. That run reaches only to 05:00 the next morning |
| Ceiling: the indicated imbalance run of about 11:47, the first to cover the delivery day | 10.54 | 10.44 | Not possible for this auction: it is published after the gate. It would be in time for the 15:30 half-hourly auction |

**Ideas from the last day.** The same 240 days and the same "before", all at the 09:00 cut-off. I fixed the pass mark first: an idea goes forward only if the error falls with a paired-by-day t of -1.5 or lower and it is better in at least two of the three samples. It then gets one run on the last third of the test weeks. That third has judged other ideas as well, so it is a held-back check and not untouched data. The mark is loose. About fifty versions were scored against it over the day, so a pass by luck is likely somewhere, and I trust the held-back run more. Four ideas passed both steps: the cables' own auctions, which are an optional switch, and the last three rows of this table. Most of these ideas need open data that the package does not download: Elexon's REMIT messages and plant availability forecasts, reservoir levels from Norway's regulator and NESO's wind turn-down volumes.

| Idea | Before | After | Outcome |
|---|---|---|---|
| A training window of 60, 182 or 365 days in place of 730, and a 60-day model averaged with the 730-day one | 10.54 | 11.98, 11.25, 10.73; averaged 10.79 | Left out. The error rises as the window shrinks. This cut the training rows only: the neighbours' forecast and the anomaly were still fitted on 730 days |
| Other ways to fit the trees: squared error in place of the median, one model for each hour of the day, CatBoost in place of LightGBM | 10.54 | 11.06, 11.29, 10.50 | Left out. The P50 is already a median model. A model for each hour sees about 700 rows, not about 17,000. CatBoost is level with LightGBM, inside noise |
| A lasso on lagged prices for each hour, four window lengths averaged (the LEAR design) | 10.54 | 13.90 | Left out. Half and half with the main model: 11.04 |
| REMIT outage messages: unavailable gas, nuclear and all-fuel MW, latest revision published by the cut-off | 10.54 | 10.45 | Left out (t = -1.2). The gain is in the first half of the days only. These were fuel totals, not each unit's place in the stack |
| Norwegian reservoir filling: the level, its gap to the usual level for the week and its four-week change | 10.54 | 10.40 | Left out. It passed the mark (t = -1.9), then gave 0.01 on the last third |
| Yesterday's gap between the system price and the day-ahead price: the mean gap over the day before the auction, its mean size, the gap in the same clock hour and the gap so far this morning, from half hours that ended at least an hour before the cut-off | 10.54 | 10.45 to 10.58 | Left out. Of three versions only the one with the same-hour gap passed the mark (10.45, t = -1.8); the day's mean gap and size alone did nothing (10.54) and adding this morning's gap made it worse (10.58). On the last third the passing version was worse, 11.80 to 11.96. I used settled system prices, not the first prints a trader has at the cut-off |
| French nuclear output, lagged prices for four more zones, French temperature weighted by population | 10.54 | 10.48 to 10.57 | Left out. None passes the mark, and one version of French output was worse than the base |
| Expected Scottish wind turn-down, from NESO's turn-down volumes and the Scottish share of the wind forecast (six versions), and high-wind days counted three times in training | 10.54 | 10.51 to 10.56; weighting 10.93 | Left out. With the day's real turn-down known in advance it is 10.48 at best |
| Flags for holiday eves, special days and the Christmas window, on top of the bank-holiday flag the GB model already has | 10.54 | 10.51 to 10.52 | Left out. The demand and wind inputs already carry most of it, on the few holiday days there are |
| NESO's limits on the cables (transfer limits) | 10.54 | 10.49 | Left out. The day's own limits go on NESO's portal from 10:30 at the earliest, after the gate, so they cannot be used for this auction. Yesterday's limits are mostly known at the cut-off (six of seven cables). As inputs they did not pass the mark (t = -0.9) |
| A stack built from what is known at the cut-off in place of metered output from two days back: nuclear from Elexon's published availability, must-run plant from its 28-day average for the hour, net imports from a small cable-flow model | 10.54 | 10.19 | Not built in. It passed the mark (t = -3.4, better in all three samples) and the last third (11.80 to 11.27, t = -2.3). It needs a cable-flow model and data the package does not download, and I have not tested it on top of the continental change, which it may overlap. The steps and the numbers are under [A stack from what is known at the cut-off](#a-stack-from-what-is-known-at-the-cut-off) |
| The neighbours' forecast given day-on-day changes, each country's own wind share, an estimate of residual load and holiday flags | 10.54 | 9.96 | Not built in: the gain is uneven, better in December and somewhat worse in windy hours than a simpler version. It passed the mark (t = -4.9) and the last third (11.80 to 11.37, t = -2.4). It is the first item under [what I want to look at next](#conclusion-and-what-i-want-to-look-at-next) |
| A quarter of the P50 taken from an Extra-Trees forest fitted on the same inputs | 10.54 | 10.35 | An optional switch, off by default. It passed the mark (t = -2.6) and the last third (11.80 to 11.52, t = -2.5). A 50% weight did not pass. See [A second kind of tree](#a-second-kind-of-tree-optional) |

### A stack from what is known at the cut-off

The stack in the package takes nuclear, must-run plant and net imports from metered output two days back, which at the cut-off is about 21 hours old on average (10 to 33 hours, depending on the hour). Late in the work I rebuilt those three from what is public by 09:00 on the day before delivery and ran the same stack on them. This is tested and not built in.

```
for each hour of delivery day D, as known at 09:00 on D-1:

nuclear       = Elexon's published available nuclear for D (latest run published by the cut-off)
                x metered nuclear / published availability over D-29 to D-2
must-run      = mean metered biomass and run-of-river hydro in the same clock hour over D-29 to D-2
net imports   = forecast of GB net cable flow from a small model (below)

CCGT needed   = residual demand - nuclear - must-run - net imports, not below zero
utilisation   = CCGT needed / Elexon's published available CCGT for D
marginal cost = (gas + carbon x 0.184) / efficiency at that utilisation + 2
regime        = surplus if utilisation < 0.05, scarcity if > 0.95, otherwise gas
```

The first three lines replace metered output from two days back. The stack lines under them are the package's own, with the efficiency line from [The stack](#the-stack), except that utilisation divides by Elexon's published available CCGT and not by the 28-day proxy. The cable-flow model is one LightGBM median model of hourly GB net flow, with the hour as an input, refitted every week on earlier delivery days up to two days before that week. The days of the last third never enter its fits. Its inputs are the forecast's own cut-off inputs, my estimates of continental load, wind, solar and residual load with their change since yesterday, metered flows from two and seven days back and NESO's cable limits for the day before.

Against metered output on the 240 days I chose on, the rebuilt inputs are closer than the two-day-old ones, and most of that is the cables:

| Input, mean absolute error in MW | Two days back | Known at the cut-off |
|---|---|---|
| Nuclear | 161 | 125 |
| Must-run plant | 652 | 587 |
| Net imports | 2,773 | 1,476 |
| CCGT needed | 2,285 | 1,280 |

The price model with the rebuilt stack in place of the old one, at the 09:00 cut-off and paired by day:

| Sample | Days | Before | After | Gain | t |
|---|---|---|---|---|---|
| The 240 days I chose on | 240 | 10.54 | 10.19 | 0.35 | -3.4 |
| The last third | 90 | 11.80 | 11.27 | 0.53 | -2.3 |

It was better in all three samples of the 240 days: by 0.53 on 94 days, 0.32 on 90 and only 0.08 on the 56 days before the test window. In the last third it was better on 54% of the 90 days. Two other versions keep the old columns and add the rebuilt ones beside them, six columns or three. They scored 10.21 and 10.22, so the form matters little. The cable-flow forecast as an input on its own gave 10.41, so the stack built on all three is about 0.2 better than that (10.41 to 10.19, t = -2.2).

Why it is not in the package:

- **The gain is uneven.** On the 240 days about two thirds of it is in October to December; the average gain per day before October is 0.16 (t = -1.9). The last third is more even, 0.45 a day before October and 0.71 after, but without its three best days its gain is 0.29.
- **It may overlap the continental change.** The cable-flow forecast on its own added nothing on top of the continental rebuild (item 4 under [what I want to look at next](#conclusion-and-what-i-want-to-look-at-next)), and I have not run the rebuilt stack on top of it. Until I have, I would not add the two gains together.
- **It needs more data and a second model.** The package downloads neither Elexon's availability forecasts nor NESO's cable limits, and the cable-flow model needs my continental estimates. The flow forecast also runs about 0.3 GW above the metered flow on average.
- **The last-third figure is from a second run.** In the first, my availability file had no rows for those days, so four of the rebuilt columns (nuclear and the three stack columns) were blank on every hour scored (12.52). I downloaded the missing days and ran the same version once more.

### Pricing parts of the day differently

After the first full backtest the main model leaned in particular places: too high in daytime surplus hours and on Saturdays, too low in scarcity hours and in hours that were tight against the previous fortnight. Those are the "before" columns in the table under [Recent pricing](#recent-pricing). So I asked whether parts of the day need to be priced in their own way, and tried 34 versions of that idea.

Each was run on two samples: 56 days of last winter, before the test window opens, and every third week of the test window (94 days). MAE of the main model, GBP/MWh:

| Idea | Last winter | Test weeks | Outcome |
|---|---|---|---|
| The model before any of this | 6.17 | 12.51 | |
| **Recent pricing:** what hours with the same residual demand cleared at over the last 14 days | **6.08** | **11.86** | **Kept** |
| One model per four-hour block of the day | 6.47 | 12.91 | Left out. Each model sees a sixth of the rows |
| One model for working days and one for the rest | 6.37 | 11.80 | Left out. Worse last winter, and see below |
| Where demand and residual demand rank against the last 14 days | 6.16 | 12.43 | Left out. Too small |
| How far the day's peak demand is from the third-highest peak of the winter so far (Triad) | 6.22 | 12.43 | Left out. Too small, and worse last winter |
| Depth of the surplus, distance from the day's trough and peak, wind in the trough | 6.15 | 12.41 | Left out. Too small |
| The same weekday last week | 6.06 | 12.54 | Left out |
| Newer training days counted for more (weight halves every 180 or 365 days) | 6.09, 6.11 | 12.22, 12.30 | Left out. It helps, but recent pricing does the same job better, and the two together are no better (11.88) |

Then, on top of recent pricing:

| Addition | Last winter | Test weeks | A second third of the test weeks | Outcome |
|---|---|---|---|---|
| Recent pricing on its own | 6.08 | 11.86 | 11.73 | |
| A third tree model, on the gap to recent pricing, in a three-way mean | 6.08 | 11.45 | 11.78 | Left out |
| The shape of the whole day: hours in surplus, mean and evening gas need, lowest and highest residual demand | 5.73 | 11.88 | 11.64 | Left out |
| The same idea as an input to the neighbours' forecast | 5.88 | 12.09 | 11.63 | Left out |
| One model for working days and one for the rest | 6.28 | 11.39 | 12.05 | Left out |
| One model per four-hour block | 6.33 | 12.38 | | Left out |
| Seven smaller ones: ranks, depth, last week's weekday, a time-of-day match, a fitted line, yesterday's miss, recency weights | 5.97 to 6.10 | 11.88 to 11.98 | | Left out. None is better on the test weeks |
| A separate P10 to P90 widening for each regime | 6.08 | 11.86 | | Left out. The same P50 and a slightly worse band |

The additions that were still undecided went to a second, separate third of the test weeks (90 days). Over all 240 days, paired by day, the third model is 0.15 better than recent pricing on its own (t = -1.3) and the day-shape inputs 0.11 (t = -1.2), and each owes its gain to one of the three samples. That is not enough to add a model or five inputs, so both stayed out. One model per kind of day was the best of all on the first third and worse than recent pricing on its own on the second.

The settings are not tuned. A window of 7, 14 or 28 days, 6, 12 or 24 hours, any kind of day, matching on gas need, and leaving out the gap column all improved the test weeks, by 0.41 to 0.73, and none was worse last winter. I kept the first setting I tried.

**How much of the gain to believe.** Recent pricing was picked on one third of the test weeks, so its gain there flatters it. The main model before and after, paired by day:

| Sample | Days | Before | After | Gain | t |
|---|---|---|---|---|---|
| The third of the test weeks it was picked on | 94 | 12.51 | 12.01 | 0.50 | -2.8 |
| The second third, used only to judge the additions | 90 | 11.98 | 11.75 | 0.22 | -1.5 |
| The last third, used to pick nothing in the default model | 90 | 12.45 | 11.80 | 0.65 | -3.8 |
| Last winter, before the test window | 56 | 6.17 | 6.08 | 0.09 | -0.8 |

The first row does not match the first table (12.01 here, 11.86 there), and the reason matters for reading all of these numbers. They are the same two inputs. In the trial they sat at the end of the input list, and ties between equally close hours fell differently in 31 of 26,118 rows. In the package they sit with the rest of the price history. LightGBM draws 80% of the columns for each tree by position, so the order alone changes the fit. I ran both models with the columns in other orders: on these 94 days the model with recent pricing scores 11.89 to 12.01 across 5 orders, and the model without it 12.40 to 12.51 across 4. So the gain on this sample does not depend on the order, and a difference of 0.1 between two rows of the tables above is noise, which is one more reason the smaller additions stayed out.

The gain I would rely on is the one on the weeks that played no part in picking it: 0.44 over 180 days (t = -3.8). Over the whole backtest it is 0.46 (t = -4.7).

**Correcting the lean that is left.** The model is still too high in daytime surplus hours and on Saturdays, so I tried the direct fix: shift each forecast by the model's own median error over the previous 4, 8 or 12 weeks, by kind of day, regime, block of the day, weekday or rank, 120 settings in all, scored on the 190 days that have 12 weeks of forecasts behind them. The best setting took 0.19 off an MAE of 12.93, the median setting 0.01, and 46% of them made it worse. The lean is not steady enough to correct: month by month it runs from GBP -4 to +26 on Saturdays and from -16 to +20 in daytime surplus hours. Left out. A later version of the same fix did no better: a correction driven by how far gas need, residual demand, demand or the wind share sits from its seasonal average for the hour, fitted for each four-hour block or over all hours. Of 128 settings on 190 days the best took 0.07 off, the median added 0.08 and 85% made it worse.

## Assumptions and limits

- **The target is N2EX, not EPEX.** Same hours, same morning, a gate 30 minutes later. They sit close together but they are not the same number, and I could not measure the gap with open data.
- **Carbon is flat at GBP 50/t plus GBP 18/t Carbon Price Support.** There is no open daily UK allowance price, so as an input carbon is a constant and does nothing until you supply prices. The table above shows what real prices change.
- **Gas is the system average price, not NBP day-ahead.** I checked it against weekly front-month NBP futures closes since 2024: the two are 2.4% apart on average and under 1% apart in level.
- **The stack uses actuals from two days back** for nuclear, must-run plant and net imports, because yesterday's are not complete at the cut-off. It does not know about an outage that starts tomorrow. A stack rebuilt from what is known at the cut-off is tested and not built in ([A stack from what is known at the cut-off](#a-stack-from-what-is-known-at-the-cut-off)).
- **Available CCGT is a proxy:** the highest CCGT output of the past 28 days. In summer, when plant is on maintenance and has not been called, it reads low.
- **The regime label over-calls surplus at night.** The stack ignores pumped-storage pumping and plant that stays on overnight for the morning, so about a third of night hours are labelled surplus.
- **The stack's efficiency line and thresholds are assumptions** (57% to 45%, 0.05 and 0.95). They are in `config.yaml`, not fitted.
- **Weather forecasts are two days old.** The open archive serves each hour's forecast at fixed ages, and two days is the youngest that is always before the cut-off. A trader would have a fresher run.
- **The neighbours are proxies.** Their wind and solar are estimated from weather at 13 points and a simple power curve, and their temperature from 16 cities, not from each country's own forecasts. The six are weighted by rough cable size, with a weight for Germany that is a judgement. Norway and Denmark are each one bidding zone out of several.
- **Continental prices are converted at a flat 0.86 GBP per EUR.** They only enter as ratios, so a few per cent of drift in the exchange rate matters little, but it is an assumption.
- **The continental result is assumed public by 13:00 UK time.** It normally arrives about 12:00. Either way the forecast only ever uses the result for the day before.
- **The embedded forecast time stamp is assumed to be UTC.** If it is UK local time, the summer runs are an hour older than assumed, which is the safe side.
- **Not built:** a unit-by-unit reading of REMIT outage messages, REMIT for the cables, how much capacity each cable has on offer, a system margin and French nuclear availability. REMIT fuel totals, French nuclear output and Norwegian reservoir levels were tested and left out (the table under "Ideas from the last day" in [What I tested and left out](#what-i-tested-and-left-out)). NESO's own limits on the cables for the day are published after the gate.
- **The capacity auction times are the cables' timetables, not measured posting times.** The optional capacity inputs assume ENTSO-E shows each result by the time in `config.yaml`. If it is later on some mornings, the backtest gain overstates what a live run would get.
- **P50 is a median.** Prices are skewed upwards, so a correct median sits a little below the mean, and a small negative bias is what it should show.
- **The band is right on average, not in every regime.** It holds 84% of prices in gas hours, 76% in surplus hours and 83% in scarcity hours. One widening per fit cannot follow that.
- **It is still too high in daytime surplus hours and on Saturdays,** by GBP 8 to 9 on average, and GBP 12 too low in scarcity hours. Recent pricing lowered the error in those hours more than the lean, and correcting the lean from the model's own recent errors did not hold up (see [Pricing parts of the day differently](#pricing-parts-of-the-day-differently)).

## Using your own prices

**EPEX prices.** Put a CSV at `data/epex_da_hourly.csv` with columns `valid_time_utc` (start of the delivery hour) and `price`, and set `target_source: csv` in `config.yaml`.

**Gas and carbon.** Put a CSV with a `date` column and either or both of `gas_p_therm` and `uka_gbp_t` anywhere under the repo and name it in `fuel_csv` in `config.yaml`. `tools/make_fuel_csv.py` builds one from daily closes downloaded from an exchange data site and joins futures contracts end to end. Both files are in `.gitignore`: check you are allowed to share prices before you commit them.

## Conclusion, and what I want to look at next

The forecast does what the brief asks: 24 hourly prices with a band, made ten minutes before the gate, from open data, with one command. Over nine months of walk-forward testing its P50 is out by GBP 11.51/MWh on average against the N2EX price, which is 40% of the naive forecast's error (11.94 and 42% before the last day's work on the start of the day). It puts the hours of a day in the right order (rank correlation 0.90) and its P10 to P90 band holds 82% of prices against a target of 80%.

Three things I took from building it:

- **Most of what is left is how far the price moves, not which way.** The hours where the model does worst are the ones where its inputs are furthest from normal, and a second model fitted to its errors finds nothing it missed ([Where it does worse](#where-it-does-worse)). The hours that cleared at GBP 50 or less, or above GBP 250, are a tenth of the test and a quarter of the error.
- **The biggest unknown at 09:10 is the continental auction,** which clears after the GB gate. The two steps I tried towards a better estimate of it each took about 0.5 off the error on the 240 days and about 0.4 on the last third. It is where I would spend the next week.
- **Most ideas do not survive an honest test.** I fixed the pass mark before looking, kept a block of days back for one final look, and left out everything that did not clear both, including ideas I liked. Most of what I tried is in [What I tested and left out](#what-i-tested-and-left-out), and little of it went in.

One limit sits over all of it. Nine months is one spring to one winter, with a single December price spike in it. My history starts in January 2024 and every fit uses two years, so a fully trained model can only be scored from January 2026. The longer run at the top of this README covers a year further back, at 39% of naive against 42%, but that year was calm and its early fits had less training. I would want a second winter before leaning on the scarcity numbers.

With more time, in the order the evidence points:

1. **The continental price.** It is the largest known gap: 22% less error on the ratio trees if it were known, and the tenth of hours where it surprises most hold 22% of what is left. A first step is tested and not built in. With day-on-day changes, each country's own wind share, an estimate of residual load and holiday flags, the neighbours' forecast went from an error of 17.6 to 15.2 GBP/MWh. The GB forecast went from 10.54 to 9.96 on the 240 days, and from 11.80 to 11.37 on the last third. The gain was uneven: against the version without residual load, the neighbours' forecast was better in December and somewhat worse in windy hours, so it needs more work before it goes in. Late in the work I found a shorter route to the same place. The change since yesterday in my estimate of continental residual load, given straight to the GB model as one input, took the 240 days from 10.54 to 9.99 (t = -4.8, better in all three samples) and the last third from 11.80 to 11.37, the same as the rebuild (unevenly: most of that is in the last 30 of its 90 days). One input is easier to explain and to keep running than a rebuilt forecast inside the forecast, so that is what I would build in first. The two are largely one gain, not two: on top of the rebuild, it and a morning term add 0.18 (t = -1.8). The operators' own day-ahead forecasts would do more. With their residual load the neighbours' error is 12.5 GBP/MWh, which is an upper bound because not all of it is out before the GB gate. The German and French wind forecasts for the next day were not yet on the ENTSO-E platform at midday the day before (I checked for 23 December), and I found no open forward-looking source for French nuclear availability. My own estimate of continental wind and solar, from weather at a handful of points, is much rougher than the operators'. So after that the next build is a fitted wind and solar forecast for each country from the weather I already hold.
2. **The top of the stack.** Scarcity hours are forecast GBP 12 too low and the first day of a spike is missed by every model here. REMIT outage messages, read unit by unit with each plant's place in the stack, could replace the 28-day proxy for available CCGT (as fuel totals they moved the error by 0.08, inside noise; I have not tested the unit-by-unit reading). Late in the work I also tried the published forecasts of available capacity by fuel and of the system margin. The published CCGT figure sits about 4 GW above my proxy, and still the error only moved from 10.54 to 10.49, inside noise (t = -0.9). So the total of plant available does not look like what is missing. Which units are out, and where they sit in the stack, might be. I would then fit the top tenth of the stack separately.
3. **Fresher weather.** The forecast uses a weather forecast made about two days before the hour it describes, because that is the youngest the open archive always has before the cut-off. A fresher run exists by the cut-off, on most mornings the midnight run of the day before (I have not measured when it is published). On a 15-day sample it had about a quarter less error in GB temperature and continental wind than the series I use, at night and during the day but not in the evening. I have not finished testing it as a price input: the archive of single runs only goes back to April 2026, so the training rows need a careful rebuild first. I would also use the spread of an ensemble as an input to the band, and more than a handful of points per country.
4. **Where the cables will run.** A quick model of GB net cable flow from the same cut-off inputs called the direction right in 84% of hours from July to December, against 73% for always saying "import". As an input to the price model it took the 240 days from 10.54 to 10.41 (t = -2.1) and added nothing on top of the continental rebuild (9.96 to 9.93), so at 09:10 a flow forecast mostly restates the continental inputs. It did more inside the stack. With net imports taken from it, and nuclear and must-run plant brought up to the cut-off as well, the 240 days went from 10.54 to 10.19 (t = -3.4) and the last third from 11.80 to 11.27 (t = -2.3) ([A stack from what is known at the cut-off](#a-stack-from-what-is-known-at-the-cut-off)). I have not run that on top of the continental change, so I do not yet know how much of it is the same gain. That run comes before building either. The scheduled flows would add something new, but they are published the evening before delivery, after the gate.
5. **The band.** It is right on average but not in every regime. I would calibrate it on a rolling window of real out-of-sample errors, split by regime, in place of one widening per fit.
6. **Daily carbon and a morning gas price.** Daily carbon took 1% off the error on the full backtest with a licensed file. The gas input is the system average price of an earlier gas day. A day-ahead NBP quote from the same morning would be fresher. I found no open source for one, but a trading desk has it.
7. **Measured publication times.** Two inputs rest on a timetable or a rule where I would rather have a measurement: the cables' capacity results, and the continental operators' load forecasts, which may be out before the gate. A small recorder that polls each source from 06:00 to 10:00 and logs when the next day first appears would settle both within a few weeks, and would say whether the capacity switch can be on by default.
8. **The auction in the brief.** I would run it on EPEX prices through the one-line switch, measure the gap to N2EX, retrain every day (the code retrains weekly only to keep the backtest short), and forecast the half-hourly auction as well.

## Layout

```
config.yaml                 every assumption in one place
.env.example                where the optional ENTSO-E key goes
src/daforecast/
    timeutil.py             delivery day, cut-off, clock-change-safe look-backs
    data/                   one module per source, plus the parquet cache
    features.py             the cut-off rule and the feature table
    stack.py                CCGT utilisation, marginal cost, regime
    anomaly.py              renewable anomaly against seasonal norms, cold and still next door
    neighbours.py           the forecast of the neighbours' day-ahead price
    nightpath.py            the night trend from the last price of the day before
    models/                 naive, similar days, matched days, lasso, gbm, extra-trees (optional), the target scaling
                            and the mixing of forecasts
    backtest.py             walk-forward loop
    metrics.py              accuracy, shape, band
    plots.py                the charts
    report.py               what the commands print, and the pages they write
    predict.py              one delivery day, live or past
    checks.py               clock checks and the neighbours table, on the real data
    cli.py                  daforecast fetch | backtest | predict | compare
tests/                      110 tests on made-up data: leakage, clock changes, stack, fuel, models, night trend, matched days, capacity, report, failed downloads
notebooks/walkthrough.ipynb the walk through, with outputs
notebooks/walkthrough.html  the same walk through as a page, for reading without Jupyter
tools/make_fuel_csv.py      builds a fuel price file from your own downloads
docs/                       charts, the two results tables shown above and the latest scores
```

## Tests

`pytest` runs 110 tests in about twenty seconds without touching the internet. They run on a small made-up data set in the same shape as the real sources. Every forecast feed in it has an extra run, published after the cut-off, that carries the value 99,999. If that value ever reaches a feature, a test fails.

- **Leakage:** a late revision is ignored, the latest run before the cut-off wins, the audit catches a late input, the neighbours' prices used are yesterday's, recent pricing reads only earlier delivery days, the last prices of the day before are the hour before the day starts and nothing later (on the clock-change days too), and the features for a day do not change when everything after its cut-off is scrambled.
- **Clock changes:** delivery days have 23, 24 and 25 hours in the right places, look-backs land on the same clock hour of the previous day, and a plain 24-hour shift is shown to leak on the 25-hour day.
- **Night trend:** the usual move is the median of its own wind band, a band seen on too few nights takes the move of all bands, the anchor is the last price plus the move over fuel cost, and it does not change when the prices being forecast do.
- **Matched days:** there is a price for every hour of a 25-hour day, the prices being forecast never reach the match, a lower last price moves the first hour fully and later hours less, and the night mix moves the first hours of each day only and keeps the band's width.
- **Stack:** marginal cost rises with utilisation and with gas, the regimes sit where the config says, and two values are checked by hand.
- **Capacity auctions:** an hour ENTSO-E leaves out repeats the one before, a 25-hour day is read whole, the key is never quoted in an error, at a 09:00 cut-off only the three early cables reach the features and at 09:10 all six do, the default cut-off is 09:10, a run published at 09:05 is used and one at 09:11 is not, the capacity inputs for a day do not change when everything after its cut-off is scrambled, the trees see them only when the switch is on, and a missing cable is counted.
- **Fuel and models:** your own price file replaces only the columns it has, every model returns one row per hour, the band widening puts the right share of prices inside and the band stays in order, each target scaling undoes itself, the Extra-Trees blend moves P50 by its weight and keeps the band (and is off in `config.yaml`), similar days are the same kind of day, come from the past and cope with a hole in the data, and the neighbours' forecast for a training day never sees that day's price.
- **Report:** the forecast text has one line per hour on 23, 24 and 25-hour days and never the same hour label twice; the compare text counts the hours inside the band and gets the sign of the miss right; the page for a day loads nothing from the web and carries every hour; the score table and the backtest page explain every column, and the day-by-day table has one row and one small chart for each day, newest first.
- **Failed downloads:** a refresh that fails, or that gets an answer with no data in it, falls back to the file already downloaded and says so, without moving the record of what the file covers; a first download that fails stops the run; a dead connection is reported by its address and kind; and a feed that stops part-way through the delivery day is named in a warning.
