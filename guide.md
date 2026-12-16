# Mini-project 4: Monte Carlo. A Year of Possible Futures for a Portfolio. A Beginner's Guide

**Mini-project:** simulate thousands of possible one-year paths for a small portfolio with two methods (a normal-distribution model and a bootstrap of real days), draw a fan chart, and learn to read the results honestly: ranges, probabilities, how many simulations you need, and how sensitive everything is to the average return.
**Part of:** the big project in `PORTFOLIO_RISK_GUIDE.md` ("Portfolio Risk Analysis"), Step 7 (and the Simulation tab of the app in Step 9). Everything you build here is reused there.
**Level:** first simulation project, light on statistics. **Time:** about 7 to 10 hours (about 5 to 7 if you already have the data kit from Mini-project 3).
**Written:** 2 December 2026. Data-source notes come from research done in November 2026 and may have changed, so verify links, versions and limits.
**For learning and personal analysis only. A simulation shows a range of "what if" outcomes under assumptions. It is not a forecast, does not recommend what to buy or sell, and is not investment advice.**

## Contents

0. Instructions for AI assistants (GitHub Copilot)
1. Project at a glance
2. Setup
3. Data: the data kit
4. Step-by-step plan (Steps 1 to 8)
5. Challenges and workarounds
6. Concepts in plain language
7. Troubleshooting
8. Learning resources
9. Plan
10. Definition of done
11. What comes next
12. Sources and research notes
- Appendix A. Decision log template
- Appendix B. Prompt cookbook for Copilot Chat
- Appendix C. Worked examples and tests

---

## 0. Instructions for AI assistants (GitHub Copilot)

**Student tip:** copy this section into `.github/copilot-instructions.md` (create the `.github` folder in the repo root) so Copilot Chat reads it automatically. Keep this guide in the repo as `MINI_4_MONTE_CARLO.md` and refer to it in your questions, for example: "Using MINI_4_MONTE_CARLO.md, explain Step 4 before I try it." Repository instructions apply to Copilot Chat, not to inline autocomplete suggestions.

### Who the student is
- Beginner in Python data tools and in statistics (just starting with mean, standard deviation and correlation). First simulation project.
- Goal: **learn deeply and eventually do projects like this alone.** Finishing fast is not the goal.
- May write in English or Spanish. Answer in the language of the question.

### Teaching-mode rules
1. Explain every concept in plain language **with a tiny numeric example (3 to 5 numbers) before any formula.** Define each statistics or finance term the first time it appears.
2. Do not write the full solution for a step. Offer hints, function names to look up, pseudo-code, or tiny syntax examples (5 lines or fewer). Write complete code only if the student explicitly asks for it ("show me the full code for ...").
3. When the student shares code or an error: say what is wrong and why, point to the line, describe the fix in words, and let the student apply it.
4. End explanations with one short question that checks understanding.
5. Always flag: reading simulation output as a prediction, daily and annual units mixed up, simulating correlated assets as if they were independent, bootstrapping assets separately, adding returns instead of compounding, missing seeds, Python loops where vectorised numpy would do, confusing simulation noise with model error, and conclusions that depend on one historical period.
6. Prefer simple, readable code with comments that explain why. Encourage tests against the examples in Appendix C.
7. Allowed tools: Python 3.10+, pandas, numpy (`np.random.default_rng`), matplotlib, scipy, yfinance, pytest, Jupyter. No deep learning or GARCH libraries unless the student asks (extensions only).
8. Reproducibility: every random draw uses a seeded `np.random.default_rng`, data are cached on disk, and the download date and package versions are recorded.
9. Stay inside the scope in Section 1. Offer anything else as an optional extension.
10. Be honest about the past versus the future. Simulations assume the future resembles the sample. Never predict returns, never tell the student what to buy or sell, and never present a result as a recommendation. If asked "what should I invest in?", say this is an educational project and not financial advice.
11. Never help commit raw datasets (data terms) or API keys to the repository.

### Project facts
- **Q1:** what range of one-year outcomes does a small portfolio show under each method (median, 5th and 95th percentiles, probability of a loss, probability of a deep drawdown)?
- **Q2:** how different are the answers from a normal-distribution model and from a bootstrap of real days?
- **Q3:** how many simulations are enough, and how sensitive are the results to the assumed average return and volatility?
- Two portfolios: 60/40 (SPY and AGG) and an equal-weight mix of SPY, AGG and GLD. They are illustrations, not recommendations.
- Repository layout: Section 2.3. Steps: Section 4. Known pitfalls: Section 5. Worked examples: Appendix C.

---

## 1. Project at a glance

### The three questions
**Q1. What could one year look like?**
Simulate 10,000 paths of 252 trading days and look at the spread of ending values and at how deep paths dip on the way.

**Q2. Does the method matter?**
Compare a model that draws daily returns from a bell curve (with the historical averages and correlations) with a bootstrap that replays randomly chosen real days. The second keeps the real crash days, the first does not.

**Q3. How far can I trust the numbers?**
Show that more simulations reduce *simulation noise* but do not fix a *wrong model*, and show how much the answers move when you change the average return.

### Deliverables
- A notebook per stage, a fan chart, a results table for both methods and both portfolios, a convergence plot, and a sensitivity table.
- A README with findings, limitations and the disclaimer.

### Out of scope
Predicting returns, optimising portfolios, VaR backtests (that is Mini-project 3), machine learning, and anything about real-money decisions.

### Pipeline

```mermaid
flowchart LR
    A["Data kit: returns, means, covariance"] --> B["Warm-up: dice and coins"]
    B --> C["One asset, many paths"]
    C --> D["Correlated portfolio"]
    C --> E["Bootstrap method"]
    D --> F["Read the results"]
    E --> F
    F --> G["Convergence and sensitivity"]
    G --> H["Compare with history and write-up"]
```

### Honest expectations
- A simulation shows what the **assumptions** imply, not what will happen.
- The assumed average return dominates a one-year range, and it is the number we know least well.
- A normal-distribution model underestimates crashes. A bootstrap reproduces only what happened in your sample.

---

## 2. Setup (about 1 hour)

### 2.1 Tools
- VS Code with GitHub Copilot, Python 3.10 or newer (check yfinance's PyPI page for its current requirement), Git, and a GitHub account.
- Jupyter notebooks inside VS Code (Google Colab is a fallback).

### 2.2 Create the environment
Work inside the repo of the big project, so everything you build is reused. If you already did Mini-project 3, you have the environment and the data: reuse them.

```bash
mkdir portfolio-risk-ml && cd portfolio-risk-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy matplotlib scipy yfinance pytest jupyter ipykernel
pip freeze > requirements.txt
git init
```

Keep yfinance up to date (`pip install -U yfinance`).

`.gitignore` (minimum):

```
.venv/
__pycache__/
.ipynb_checkpoints/
.env
data/raw/
data/interim/
```

### 2.3 What this mini-project adds to the repository

```
portfolio-risk-ml/
├── MINI_4_MONTE_CARLO.md
├── .github/copilot-instructions.md   # copy of Section 0
├── data/
│   ├── raw/                   # downloaded prices, download date in the file name (NOT committed)
│   ├── interim/               # returns (NOT committed)
│   └── external/tickers.csv
├── notebooks/
│   ├── 01_data_kit.ipynb              # skip if you did Mini-project 3
│   ├── 02_warmup_dice.ipynb
│   ├── 03_one_asset_paths.ipynb
│   ├── 04_portfolio_paths.ipynb
│   ├── 05_bootstrap.ipynb
│   └── 06_results_convergence.ipynb
├── src/
│   └── simulate.py            # tested simulation functions (optional, Step 8)
└── reports/
    ├── figures/
    └── decisions.md
```

### 2.4 Working habits
- One question per notebook, with markdown cells explaining what you do and why.
- "Restart and run all" before every commit.
- **Seed every random draw** and write the seed in the notebook, so anyone can reproduce your figures.
- **Download once, save to disk, then work from the saved file.**
- Debug with 1,000 paths. Run the final results with 10,000 or more.
- Keep a decision log in `reports/decisions.md` (date, decision, reason).
- Commit at the end of each step.

### 2.5 Data and legal hygiene
- Yahoo Finance data comes through an unofficial tool. yfinance describes itself as intended for research and educational purposes and tells you to read Yahoo's terms. Do not commit or redistribute the raw data. Tell readers in the README how to download it.
- Never commit API keys.
- Put this sentence in your README: "This project is for educational purposes and is not investment advice. Simulations are not forecasts."

---

## 3. Data: the data kit

> **Important:** I could not run the downloads from my research environment, so I have **not tested these sources end to end**. Step 1 makes you test the download yourself. Limits and behaviour below come from documentation and recent reports and may have changed.

### 3.1 What you need
- **Daily adjusted prices** for three ETFs (SPY, AGG, GLD) from 2015-01-01 to the latest complete trading day (about 3,000 rows). If you did Mini-project 3 you already have six ETFs saved: use that file.
- Everything in **USD**, one trading calendar.
- A **saved local copy** with the download date in its name.

### 3.2 Sources

| ID | Source | How you get it | Main caution |
|----|--------|----------------|--------------|
| A | Yahoo Finance through `yfinance` | Python package, no key | Unofficial. Rate-limit errors (`YFRateLimitError`) are widely reported. Intended for research and education; Yahoo's terms apply |
| B | Kaggle price snapshots (for example "Stock Market Dataset" by jacksoncrow) | CSV download | Some stop years ago. Check end dates, adjusted prices, ETF coverage |
| C | Stooq | Manual CSV download from the website | Programmatic download reportedly needs an API key since March 2026 |
| D | Alpha Vantage | Free API key, about 25 requests per day | Tight limits. Check which endpoints are free |

### 3.3 Notes on yfinance (the main source)
- Docs: https://github.com/ranaroussi/yfinance Install or upgrade with `pip install -U yfinance`.
- `yf.download(list_of_tickers, start=..., end=...)` returns one table with **two-level columns** (price type, ticker) by default.
- Recent versions default to `auto_adjust=True`: `Close` is **already adjusted** for splits and dividends and there is no `Adj Close` column.
- `end` is **exclusive**: to include a day, ask for the following day.
- **Rate limits:** many users report `YFRateLimitError`. What helps: upgrade `yfinance` and `curl_cffi` together, download all tickers in **one call**, wait and retry, and cache the result. An **empty table can be a swallowed rate-limit error**, so read the log messages.

### 3.4 Conventions to settle before you start
- **Adjusted prices only.**
- **Daily data, 252 trading days per year** (a convention). One simulated year is 252 steps.
- **Simple returns** (today's price divided by yesterday's, minus 1). Paths are built by **compounding**: multiply by (1 + return) each day.
- **Constant weights** (rebalanced every day). State this assumption on your page.

### 3.5 The assets and the two portfolios (edit `data/external/tickers.csv`)

| Ticker | What it is |
|--------|------------|
| SPY | US large-company stocks (S&P 500 ETF) |
| AGG | US aggregate bond market |
| GLD | Gold |

| Portfolio | Weights |
|-----------|---------|
| 60/40 | 60% SPY, 40% AGG |
| Equal weight | One third each in SPY, AGG and GLD |

These are illustrations for learning, not recommendations.

### 3.6 If the download fails (plan B)
1. Upgrade `yfinance` and `curl_cffi`, download all tickers in one call, and retry later.
2. Run the download in Google Colab (a different network), save the CSV, and download it to your computer.
3. Use a Kaggle snapshot (option B) and state its end date in the limitations.
4. Download a few CSVs by hand from Stooq (option C).
5. Use Alpha Vantage for a few tickers over several days (option D).
Whatever works, **save it under `data/raw/` with the date in the file name and log it in `reports/decisions.md`.**

### 3.7 Data checklist
- [ ] Row count and first valid date per ticker.
- [ ] Missing values per ticker, explained.
- [ ] Largest daily moves inspected (beyond about 20% in one day needs an explanation).
- [ ] Index sorted, no duplicate dates.
- [ ] A plot of the assets rebased to 100 at the start, to see the data looks sane.

---

## 4. Step-by-step plan

Every step uses the same template so you (and Copilot) always know where you are: **Goal, Inputs, Outputs, Concepts, Tasks, Look up, Acceptance criteria, Pitfalls, Self-check, Ask Copilot.** "Look up" lists function names to find in the documentation. Try to write the code yourself first, and test it on the examples in Appendix C.

---

### Step 1. Data kit: returns, averages and covariance (about 1 to 1.5 hours; skip the download if you did Mini-project 3)

**Goal:** daily returns for three assets, and the numbers a simulation needs: the average return of each asset, its volatility, and how the assets move together.
**Inputs:** the assets and portfolios in Section 3.5.
**Outputs:** `data/raw/prices_<download-date>.csv`, `data/interim/returns.csv`, `notebooks/01_data_kit.ipynb`, and a small table of the simulation inputs.

**Concepts:** adjusted price, simple return, mean vector, covariance matrix, correlation.

**Tasks**
1. Download the three tickers in **one call** from 2015-01-01 with adjusted prices (or load the six-ETF file from Mini-project 3 and select three columns). Save it with the download date in the file name and log it in `reports/decisions.md`.
2. Run the checklist in Section 3.7.
3. Compute simple daily returns and drop the first (empty) row.
4. Compute the **mean vector** (average daily return of each asset), the **covariance matrix**, and the **correlation matrix**.
5. Check the covariance matrix: its diagonal should equal each asset's variance (volatility squared).
6. Build a small table: per asset, daily mean, daily volatility, annualised mean (times 252) and annualised volatility (times the square root of 252). Check that annualised volatility is in a sensible range (Appendix C.7).

**Look up:** `yf.download` (arguments `start`, `end`, `auto_adjust`, `group_by`), `pct_change`, `DataFrame.mean`, `DataFrame.cov`, `DataFrame.corr`, `np.sqrt`, `np.diag`, `to_csv`, `read_csv`.

**Acceptance criteria**
- A saved raw file you can reload without internet.
- A table of daily and annualised mean and volatility that passes the sanity ranges.
- The covariance diagonal equals the variances.

**Pitfalls**
- Re-downloading on every run.
- Looking for `Adj Close` when `Close` is already adjusted.
- Percent versus decimal, and daily versus annual numbers.

**Self-check:** If you simulate daily steps, should you feed in the annual mean or the daily mean?
**Ask Copilot:** "Explain a covariance matrix with two assets and four days of returns. Don't write my code."

---

### Step 2. Warm-up: Monte Carlo with dice and coins (about 0.5 to 1 hour)

**Goal:** understand what simulation is, what a seed does, and how accuracy improves with the number of simulations, before touching finance.
**Inputs:** none.
**Outputs:** `notebooks/02_warmup_dice.ipynb`, a table of estimates, and one plot.

**Concepts:** random number generator, seed, simulation, law of large numbers, standard error.

**Tasks**
1. Estimate the probability of getting **at least one six in four rolls of a die** by simulation, using 100, 1,000, 10,000 and 100,000 experiments. Compare each estimate with the exact answer (Appendix C.1).
2. Plot the estimate against the number of experiments (log scale on the x axis) with the exact value as a horizontal line.
3. Repeat with two different seeds, and with the same seed twice. What changes and what does not?
4. Compute the standard error `sqrt(p * (1 - p) / N)` for each N and compare with your errors.
5. Write one sentence: by how much must N grow to cut the error in half?

**Look up:** `np.random.default_rng(seed)`, `rng.integers`, `rng.random`, `np.any`, `mean` of a boolean array, `plt.semilogx` or `plt.xscale("log")`, `plt.axhline`.

**Acceptance criteria**
- A table and a plot where the estimates approach the exact value.
- A written answer about how error shrinks with N.

**Pitfalls**
- No seed (you cannot reproduce your plot).
- Python loops where one numpy array operation would do.
- Off-by-one in `integers` (the upper limit is exclusive).

**Self-check:** Why does a 100 times larger N improve the accuracy by only 10 times?
**Ask Copilot:** "Explain a random number generator and a seed with a coin-flip example. Then quiz me."

---

### Step 3. One asset, many paths (about 1 to 1.5 hours)

**Goal:** simulate many one-year paths of SPY, assuming daily returns follow a bell curve with the historical mean and volatility, and draw a fan chart.
**Inputs:** the daily mean and standard deviation of SPY from Step 1.
**Outputs:** `notebooks/03_one_asset_paths.ipynb`, a fan chart, and a table of ending-value percentiles.

**Concepts:** normal distribution, vectorised simulation, compounding, percentile bands.

**Tasks**
1. Draw an array of daily returns with 252 rows (days) and N columns (paths) from a normal distribution with the historical daily mean and standard deviation. Start with N = 1,000.
2. Turn them into wealth paths: starting at 1, multiply by (1 + return) each day (a cumulative product along the days axis).
3. Look at the ending values: median, 5th and 95th percentiles, and the share of paths that end below 1.
4. Plot 20 sample paths, then draw the **fan chart**: at each day, the 5th, 25th, 50th, 75th and 95th percentile across paths, as shaded bands.
5. Run the sanity checks in Appendix C.2: with zero volatility the paths collapse to compound growth, and the spread of log outcomes is about volatility times the square root of 252.
6. Raise N to 10,000.

**Look up:** `rng.normal(loc, scale, size=(252, N))`, `np.cumprod(axis=0)`, `np.percentile(axis=1)`, `np.median`, `plt.plot`, `plt.fill_between`.

**Acceptance criteria**
- A labelled fan chart and a percentile table.
- The checks in Appendix C.2 pass.

**Pitfalls**
- Adding returns instead of compounding.
- Forgetting the `1 +` before the cumulative product.
- Using annual numbers in a daily simulation (or the reverse).
- Plotting 10,000 lines (slow and unreadable): plot 20 to 50.
- Getting the axis wrong (percentiles must be taken across paths, for each day).

**Self-check:** Why is the median ending value lower than the mean ending value?
**Ask Copilot:** "Explain compounding with a +10% then -10% example, and why simulated mean and median differ."

---

### Step 4. A portfolio with correlated assets (about 1 to 1.5 hours)

**Goal:** simulate the three assets **together** so their correlation is preserved, then build the portfolio paths.
**Inputs:** the mean vector and covariance matrix from Step 1, the two portfolios.
**Outputs:** `notebooks/04_portfolio_paths.ipynb`, a fan chart per portfolio, and an ending-value table.

**Concepts:** multivariate normal distribution, covariance matrix, constant weights.

**Tasks**
1. Draw daily returns for all assets at once from a multivariate normal with your mean vector and covariance matrix, with 252 days and N paths. Check the shape of the result (days, paths, assets).
2. Combine the assets into portfolio daily returns using the weights (a weighted sum across the asset axis).
3. Compound into wealth paths and draw the fan chart for both portfolios.
4. **Check the model:** the correlation of the simulated asset returns should be close to the historical correlation, and the volatility of each simulated asset close to its historical volatility.
5. Check the portfolio volatility: the standard deviation of the simulated daily portfolio returns should be close to the one from the formula with the covariance matrix (see Appendix C.4).
6. Compare the two portfolios: ranges, probabilities of loss.
7. Repeat once with **independent** assets (zero correlation) and see how the portfolio range changes.

**Look up:** `rng.multivariate_normal(mean, cov, size=(252, N))`, `np.einsum` or `@` for the weighted sum, `np.corrcoef`, `reshape`, `np.std`.

**Acceptance criteria**
- Fan charts for both portfolios.
- The correlation and volatility checks pass.
- A written sentence on what independence does to the range.

**Pitfalls**
- Simulating each asset on its own (the correlations disappear and the portfolio risk is wrong).
- Shape confusion between days, paths and assets.
- Memory: 252 days by 100,000 paths by 3 assets is about 600 MB of numbers. Use 10,000 paths.

**Self-check:** If you simulate stocks and bonds as independent, will the 60/40 portfolio look riskier or safer than the correlated version, and why?
**Ask Copilot:** "Explain the multivariate normal in words: what do the covariance matrix and the mean vector control?"

---

### Step 5. The bootstrap method (about 1 to 1.5 hours)

**Goal:** simulate by replaying randomly chosen **real** days instead of drawing from a bell curve.
**Inputs:** the historical returns of the three assets.
**Outputs:** `notebooks/05_bootstrap.ipynb`, fan charts, and a comparison with the normal model.

**Concepts:** bootstrap (resampling with replacement), keeping a whole day together, block bootstrap.

**Tasks**
1. For each of the 252 steps of each path, pick a random historical day (with replacement) and take that day's returns for all assets **together** (the same row).
2. Do it without loops: draw an array of random row positions with 252 rows and N columns, and use it to pick the portfolio's daily return.
3. Compound into wealth paths and draw the fan chart for both portfolios.
4. Compare with the normal model: the 5th and 95th percentiles of ending values, the probability of a loss, and the worst paths. Which method shows worse bad cases, and why?
5. **Block bootstrap:** pick random starting days and take blocks of 20 consecutive days (13 blocks make 260 days; cut to 252). This keeps volatility clustering (calm and turbulent stretches). Compare with the plain bootstrap.
6. Write what the bootstrap can and cannot do (it can only replay what happened in your sample).

**Look up:** `rng.integers(0, T, size=(252, N))`, array indexing with an index array, `np.cumprod`, `np.percentile`.

**Acceptance criteria**
- Fan charts and a comparison table for bootstrap versus normal.
- A block-bootstrap variant and a written comparison.

**Pitfalls**
- Bootstrapping each asset separately (this breaks the relationships between assets).
- Sampling prices instead of returns.
- Sampling without replacement.
- A block that runs past the end of the data.

**Self-check:** Why does the bootstrap show more extreme bad cases than the normal model, using the same data?
**Ask Copilot:** "Explain the bootstrap with a deck of ten cards and why we draw whole days."

---

### Step 6. Read the results (about 1 hour)

**Goal:** turn the paths into numbers and sentences you can defend.
**Inputs:** the simulated wealth paths from Steps 4 and 5.
**Outputs:** `notebooks/06_results_convergence.ipynb` (first part) and a results table.

**Concepts:** percentiles, probabilities as frequencies, path-dependent measures (drawdown on each path).

**Tasks**
1. For each method and portfolio, compute: the median one-year return, the 5th and 95th percentiles, the probability of ending below the start, and the probability of ending more than 10% and more than 20% below the start.
2. Compute the **maximum drawdown of each path** and the probability that a path's maximum drawdown reaches 20% or worse.
3. Compute the average of the worst 5% of ending outcomes (an Expected Shortfall of the year).
4. Put everything in one table: two methods by two portfolios.
5. Write three sentences in plain language, each starting with "Under these assumptions ...".

**Look up:** `np.maximum.accumulate(axis=0)`, `np.min(axis=0)`, mean of a boolean array, `np.percentile`.

**Acceptance criteria**
- A complete results table.
- Per-path drawdown verified on a tiny path (Appendix C.5).
- Three plain-language sentences, none of which says "will".

**Pitfalls**
- Mixing up the ending value with the path (a path can dip 25% and still end positive).
- Reading a probability as a prediction.
- Axis mistakes in the per-path calculations.

**Self-check:** A path ends at +8% but dipped to -25% on the way. Which of your numbers sees the dip?
**Ask Copilot:** "Explain 'probability' in a simulation as a frequency, and quiz me on one example."

---

### Step 7. Convergence and sensitivity (about 1 hour)

**Goal:** know how many simulations you need, and how much the answers depend on your assumptions.
**Inputs:** your simulation code.
**Outputs:** `notebooks/06_results_convergence.ipynb` (second part), a convergence plot, and a sensitivity table.

**Concepts:** simulation noise versus model error, standard error, sensitivity analysis.

**Tasks**
1. **Convergence:** repeat the simulation of one portfolio with N = 100, 1,000, 10,000 and 100,000 paths, each with several seeds. Plot the 5th percentile and the probability of a loss against N. Do the estimates stabilise?
2. **Seeds:** the same seed must reproduce your numbers exactly. Different seeds should differ only a little at large N. That difference is **simulation noise**.
3. **Mean sensitivity:** repeat with the average returns set to zero, then halved, then the historical values. How much of the range comes from the assumed average?
4. **Volatility sensitivity:** repeat with volatilities scaled by 0.8 and by 1.2.
5. **Window sensitivity:** estimate the means and covariance using only the last five years instead of the whole sample, and compare.
6. Write a conclusion: what drives the range most, the average return or the volatility? Which uncertainty can more paths remove, and which can they not?

**Look up:** a loop over N and seeds (this is a good place for a small function), `np.percentile`, mean of a boolean array, `plt.errorbar` or plotting several seeds.

**Acceptance criteria**
- A convergence plot with several seeds, and a sensitivity table.
- A written conclusion that separates simulation noise from model error.

**Pitfalls**
- Confusing simulation noise (shrinks with N) with model error (does not shrink).
- Too few seeds to see the noise.
- Memory problems at 100,000 paths (reduce days, assets or batch the work).

**Self-check:** Why does 1 million paths not make the model more correct?
**Ask Copilot:** "Explain simulation noise versus model error with a coin that I wrongly think is fair."

---

### Step 8. Compare with history and write up (about 0.5 to 1 hour, plus about 1 hour for the optional module)

**Goal:** compare the simulations with what actually happened, and publish an honest write-up.
**Outputs:** the comparison figure, `README.md`, an optional `src/simulate.py` with tests.

**Concepts:** rolling windows, overlapping samples, honest limitations.

**Tasks**
1. Compute the real 252-day returns of each portfolio over every rolling window in your history. Plot their histogram next to the simulated ending returns. Compare the median and the 5th and 95th percentiles.
2. Write why they differ: historical windows overlap (far fewer independent samples than it seems), and your sample's average return is specific to one period.
3. **Optional module:** move the simulation into functions in `src/simulate.py` (inputs: mean vector, covariance, weights, days, paths, seed; output: wealth paths), and write tests from Appendix C. The big project's app reuses them.
4. Write the README: the three questions with short answers, data and download date, method, results table, fan charts, convergence plot, sensitivity table, limitations, the disclaimer, and how to reproduce.

**Look up:** `rolling(252).apply` or a cumulative-product trick for rolling returns, `plt.hist` with `alpha`, `np.percentile`.

**Acceptance criteria**
- Fresh clone, install `requirements.txt`, download data per the README, run notebooks in order: it works.
- Every figure has a one-sentence takeaway.
- The limitations section mentions at least: assumptions, the normal model's thin tails, the sample period, constant weights, and that simulations are not forecasts.

---

## 5. Challenges and workarounds

| # | Challenge | Why it matters | Workarounds |
|---|-----------|----------------|-------------|
| 1 | Yahoo rate limits or empty downloads | No data, or results that change | Upgrade `yfinance` and `curl_cffi`; one call; cache; plan B in Section 3.6 |
| 2 | Daily versus annual units | Paths explode or collapse | Daily numbers for daily steps; sanity checks in Appendix C |
| 3 | Assets simulated independently | Portfolio risk is wrong | Draw all assets together from the multivariate normal; check the correlation |
| 4 | The average return dominates a one-year range | You mostly see your assumption | Sensitivity runs with the mean at zero and halved; focus on volatility and downside |
| 5 | The normal model has thin tails | It underestimates crashes | Compare with the bootstrap; mention it in the limitations |
| 6 | The plain bootstrap ignores volatility clustering | Calm and turbulent stretches get mixed | Block bootstrap |
| 7 | Simulation noise versus model error | More paths can feel like more truth | Convergence plot with several seeds; say which error shrinks |
| 8 | No seed | Results cannot be reproduced | `np.random.default_rng(seed)` everywhere |
| 9 | Loops and memory | Slow runs, crashes | Vectorise; debug with 1,000 paths; 10,000 for results |
| 10 | Reading output as a forecast | Wrong confidence | "Under these assumptions ..." wording; disclaimer |
| 11 | The sample period (2015 to 2026) was good for stocks | The historical mean flatters the results | Mean sensitivity; shorter or different windows |
| 12 | Overlapping historical windows | History has fewer independent samples than it seems | Say so when comparing with simulations |
| 13 | Constant weights and no costs | Results look better than reality | State the assumption |
| 14 | Terms and licences | Public repos can break rules | Do not commit raw data; cite sources |

---

## 6. Concepts in plain language

Every concept has a tiny example. The numbers are checked in Appendix C.

### Random numbers and simulation
- **Monte Carlo simulation:** use random numbers to generate many possible outcomes and study their spread. It estimates what is hard to calculate by hand.
- **Random number generator and seed:** a computer's "random" numbers come from a recipe. The **seed** is the starting point: the same seed gives the same numbers. `np.random.default_rng(42)` always starts with 0.3047, -1.0400, 0.7505 for normal draws.
- **Probability as a frequency:** the share of simulated runs in which something happens. Getting at least one six in four rolls of a die has an exact probability of 0.5177, and a simulation approaches it as N grows.
- **Law of large numbers and standard error:** the error of a simulated probability is about `sqrt(p * (1 - p) / N)`. For p near 0.5 that is 0.05 with 100 runs, 0.005 with 10,000 runs. 100 times more runs give 10 times more accuracy.
- **Simulation noise versus model error:** more runs shrink the first. Nothing but a better model shrinks the second.

### Returns and paths
- **Simple return and compounding:** a price going 100 to 102 is +2%. A path is built by multiplying by (1 + return) each day, **not** by adding returns. +10% then -10% leaves you at -1%.
- **Annualisation:** mean times 252, volatility times the square root of 252. A daily volatility of 1% is about 15.9% per year. A daily mean of 0.04% compounds to about 10.6% over 252 days.
- **Median versus mean of ending wealth:** compounding makes the ending values skewed, so the average ending wealth is above the median.
- **Drawdown of a path:** the fall from that path's previous peak. A path can end up and still have dipped 25% on the way.

### Models of daily returns
- **Normal model:** each day is a draw from a bell curve with the historical mean and standard deviation. Real returns have more extreme days, so it understates crashes.
- **Mean vector and covariance matrix:** the average return of each asset, and a table of how each pair moves together (the diagonal holds the variances).
- **Multivariate normal:** draws a whole day for all assets at once, with the right averages and the right co-movement.
- **Bootstrap:** instead of a bell curve, pick real days at random with replacement. It keeps real crash days and real relationships but only knows your sample.
- **Block bootstrap:** pick blocks of consecutive days (for example 20), which keeps calm and turbulent stretches together.

### Reading results
- **Percentile band and fan chart:** at each day, the 5th, 25th, 50th, 75th and 95th percentile across paths, drawn as shaded bands.
- **Sensitivity analysis:** change one assumption at a time (the mean, the volatility) and see how much the answer moves.
- **Constant weights:** the portfolio is rebalanced to the same weights every day. A simplification to state.

---

## 7. Troubleshooting

| Symptom | Likely cause | What to try |
|---------|--------------|-------------|
| `YFRateLimitError` or an empty table | Rate limiting, possibly swallowed by `download` | Read the log; upgrade `yfinance` and `curl_cffi`; download once and cache; plan B in Section 3.6 |
| `KeyError: 'Adj Close'` | Recent yfinance already adjusts `Close` | Use `Close` |
| `ValueError: operands could not be broadcast` | Array shapes do not match | Print the shapes (days, paths, assets) and check the axes |
| `MemoryError` or a very slow run | Too many paths or assets at once | Debug with 1,000 paths; use 10,000 for results; batch the runs |
| Results change on every run | No seed | Create one `default_rng(seed)` and pass it around |
| Wealth paths explode or collapse | Annual numbers in a daily simulation (or the reverse) | Check units against Appendix C.2 |
| Warning that the covariance matrix is not positive semi-definite | NaNs or duplicated assets | Check for NaNs and identical columns |
| Fan chart looks like a solid block | Plotting thousands of lines | Plot 20 to 50 paths, then bands from percentiles |
| Probabilities are exactly 0 or 1 | Too few paths, or an extreme assumption | Increase N; check the inputs |
| Percentiles look odd | Wrong axis | Percentiles across paths for each day (`axis=1` for days by paths) |

---

## 8. Learning resources

- **StatQuest (YouTube):** the normal distribution, standard deviation, bootstrapping, Monte Carlo ideas.
- **Khan Academy, Statistics and probability (free):** probability, normal distribution: https://www.khanacademy.org/math/statistics-probability
- **NumPy documentation:** the random Generator (`np.random.default_rng`): https://numpy.org/doc/stable/reference/random/generator.html
- **Kaggle Learn (free, short):** "Pandas" and "Data Visualization": https://www.kaggle.com/learn
- **matplotlib documentation:** `fill_between` for the fan chart.
- **yfinance documentation:** https://github.com/ranaroussi/yfinance
- **Investopedia:** the definition of Monte Carlo simulation (for vocabulary, then verify with your own code).

---

## 9. Plan

About 7 to 10 hours in total. Each session ends with a commit and a three-line note in `reports/decisions.md` (where I stopped, what is next, open questions).

| Session | Steps | Milestone |
|---------|-------|-----------|
| 1 | Setup, Step 1 | Returns, mean vector and covariance matrix |
| 2 | Step 2, Step 3 | Dice warm-up plot, fan chart for one asset |
| 3 | Step 4 | Correlated portfolio paths with checks |
| 4 | Step 5 | Bootstrap and block bootstrap |
| 5 | Step 6, Step 7 | Results table, convergence plot, sensitivity table |
| 6 | Step 8 | Comparison with history and the README |

If you fall behind, skip the block bootstrap and the window sensitivity. Never skip the seeds, the correlation check in Step 4, the convergence plot, or the limitations section.

---

## 10. Definition of done

- [ ] Raw data saved with its download date, and the data checklist complete.
- [ ] Dice warm-up with estimates approaching the exact value and a note on error versus N.
- [ ] One-asset simulation with a fan chart and the Appendix C.2 checks passing.
- [ ] Correlated portfolio simulation, with the correlation and volatility checks passing.
- [ ] Bootstrap (and block bootstrap) compared with the normal model.
- [ ] Results table: median, 5th and 95th percentiles, probability of loss, probability of deep drawdown.
- [ ] Convergence plot with several seeds, and a sensitivity table (mean, volatility, window).
- [ ] Comparison with historical rolling one-year returns.
- [ ] README with the disclaimer, results, limitations and reproduction steps. No raw data or keys in the repo.
- [ ] You can explain simulation noise versus model error without notes.

---

## 11. What comes next

- **The big project:** you have finished Step 7 of `PORTFOLIO_RISK_GUIDE.md`. Your simulation functions become the Simulation tab of the app in Step 9.
- **Mini-project 3 (How bad can it get):** VaR, Expected Shortfall, drawdowns and a backtest, if you have not done it yet.
- **Extensions:** a heavier-tailed distribution (the Student t), volatility that changes over time (a simple GARCH idea), monthly contributions or withdrawals, other horizons, antithetic variates (a variance-reduction trick), and stress scenarios where you force a crash into the simulation.

---

## 12. Sources and research notes (as of 2 December 2026)

| Topic | Source | What it supported |
|-------|--------|-------------------|
| yfinance purpose and terms | https://pypi.org/project/yfinance and https://github.com/ranaroussi/yfinance | Described as research and education tooling; refer to Yahoo's terms for data rights |
| yfinance rate limits and defaults | https://github.com/ranaroussi/yfinance/issues/2422 and https://dev.to/felixnullbyte/yfinance-yfratelimiterror-fix-diagnose-and-recover-4be4 | `YFRateLimitError` reports; `auto_adjust` default is True; `end` is exclusive; a throttle can come back as an empty table; upgrade `yfinance` and `curl_cffi` together |
| Stooq change | https://github.com/pydata/pandas-datareader/issues/1012 | Report that Stooq's CSV download needs an API key since March 2026 |
| Alpha Vantage | https://www.alphavantage.co/support/api-key | Free key, about 25 requests per day |
| Copilot instructions | https://docs.github.com/en/copilot/concepts/prompting-and-context/custom-instructions | `.github/copilot-instructions.md` |

**Not verified by me (check them in Step 1):**
- That a yfinance download works from your network today, and its current rate-limit behaviour.
- The end dates and columns of any Kaggle snapshot, and whether Stooq's manual CSV download still works.
- The NumPy documentation link (I did not open it).

---

## Appendix A. Decision log template (`reports/decisions.md`)

```
## YYYY-MM-DD, Step N
- Decision:
- Reason:
- Alternatives considered:
- Effect on results:
- Where I stopped / next / open questions:
```

## Appendix B. Prompt cookbook for Copilot Chat

Paste these (adjust the step number) when you are stuck. They keep Copilot in teaching mode.

1. "Using MINI_4_MONTE_CARLO.md, explain Step N in simple words with a tiny numeric example, then give me a checklist. Do not write the code."
2. "I got this error: [paste]. Explain what it means, which line causes it, and how to think about the fix. Let me apply it."
3. "Here is my code for Step N: [paste]. Check it for unit mistakes (daily versus annual), axis mistakes, missing seeds and loops that could be vectorised. Explain, don't rewrite."
4. "My simulated result looks wrong: [paste]. Which two checks from Appendix C can I run to find the problem?"
5. "Explain [concept] with an analogy and five made-up numbers, then ask me two questions to check I understood."
6. "Which numpy functions should I read to do [task]? Give names and one sentence each, no full code."
7. "Quiz me on Section 6, one question at a time, and tell me why my answer is right or wrong."
8. "I am stuck for 20 minutes. Give me a hint, not the solution. If it is still not enough, give a bigger hint."
9. "Show me the full code for Step N." (Use this only after you tried; then read it line by line and explain it back.)

## Appendix C. Worked examples and tests

Use these to test your own code (a function that fails these is wrong).

**C.1 Dice and standard error:** the exact probability of at least one six in four rolls is `1 - (5/6)^4 = 0.5177`. The standard error of a simulated estimate is `sqrt(p * (1 - p) / N)`: about 0.0500 with N = 100, 0.0158 with 1,000, 0.0050 with 10,000 and 0.0016 with 100,000. (One run with seed 7 gave 0.5500, 0.5140, 0.5211 and 0.5160, all within about two standard errors of the exact value. Your numbers will differ with another seed.)

**C.2 One-asset sanity checks** (daily mean 0.04%, daily volatility 1%, 252 days):
- With zero volatility, every path ends at `1.0004^252 = 1.106` (a gain of 10.6%).
- The spread of log outcomes is about `1% * sqrt(252) = 15.87%`.
- With 200,000 simulated paths I got a median ending value of about 1.092, a mean of about 1.106, a 5th percentile of about 0.84, a 95th percentile of about 1.42, and about 28.8% of paths ending below 1. Your numbers should be close with a large N.
- Same seed gives the same numbers. `np.random.default_rng(42).normal(size=3)` gives 0.3047, -1.0400, 0.7505.

**C.3 Block bootstrap arithmetic:** with blocks of 20 days you need 13 blocks to cover 252 days (260 days in total), so you cut the last 8.

**C.4 Correlation check for the multivariate normal:** with daily volatilities 1.1% and 0.4% and a correlation of 0.2, a large simulated sample shows a correlation near 0.20 and volatilities near 1.1% and 0.4% (my check with 20,000 paths gave 0.200). The portfolio volatility is `sqrt(w' * Cov * w)`: for two assets and weights 50/50 with volatilities of 20% and 10% (annual) and a correlation of 0.3, it is 12.45%.

**C.5 Drawdown per path:** the wealth paths `[1, 1.1, 0.99, 1.05]`, `[1, 0.9, 0.8, 0.85]` and `[1, 1, 1.05, 1.1]` have maximum drawdowns of -10%, -20% and 0%.

**C.6 Memory:** an array of 252 days by 10,000 paths by 3 assets holds 7.56 million numbers (about 60 MB). With 100,000 paths it is about 600 MB.

**C.7 Rough sanity ranges** (2015 to 2026, orders of magnitude only):
- Annualised volatility: broad stock ETFs roughly 15% to 25%; broad bond ETF roughly 3% to 8%; gold roughly 12% to 18%.
- If your simulated one-year 5th to 95th percentile range for a 60/40 portfolio is only a few percent wide, or hundreds of percent wide, you have a units error.

**C.8 Tests to write (plain `assert` statements or `pytest`):** the zero-volatility terminal value on C.2, the seeded draws on C.2, the block arithmetic on C.3, the correlation and volatility check on C.4, the per-path drawdown on C.5, and a shape check (days, paths) on every simulation function.