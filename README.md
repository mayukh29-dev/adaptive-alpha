# Adaptive Alpha — AI Stock Research Beta

A Streamlit research dashboard demonstrating a **price-only historical proxy** of the Adaptive Alpha investing research project, plus a question-answering Stock Research Agent.

## Simplified stock-scoring homepage (Phase 1)

The app opens by default to a single-stock research screen. Enter a ticker to see the current 0–100 Momentum, Recovery and standard Hybrid scores. The standard Hybrid remains fixed at 60% Momentum / 40% Recovery. Visitors can change a separate **custom Hybrid** with a 0–100% Momentum slider; the Recovery weight is automatically 100% minus Momentum, and a reset button restores 60/40. These custom weights do **not** change the historical research models, imply a validated return forecast, or authorize Buy/Hold/Sell ratings.

The homepage now includes **historical score trends** (1, 3, 6, or 12 calendar months) from the same daily adjusted close signals used in the current score cards. Changing the user Hybrid weight updates its entire historical custom-score line, while the baseline 60/40 line stays fixed. Users can download chart data as CSV. A score chart is not a return backtest and cannot validate customized strategy performance.\n\nThe homepage also supports **side-by-side comparison of 2–3 stocks**. Enter comma-separated tickers, click **Compare stocks**, and see each stock's Momentum, Recovery, original 60/40 Hybrid, and user-weighted Hybrid scores. The same custom-weight slider reranks comparisons without refetching market data; results can be exported as CSV. Market scores for each ticker show the adjusted-close date, and differing dates are flagged. Comparison ranks are descriptive, not predicted returns.

### Sector average scorecard

After running **All sectors (66 stocks)**, the discovery page displays an **11-sector scorecard** above the individual sector leaders and ranking tables. It computes an equal-weight arithmetic mean of the successfully scored representative stocks for each sector: **Avg Momentum, Avg Recovery, Avg Standard Hybrid, Avg Custom Hybrid**. A bar chart ranks sector averages using the selected ranking metric, while a table shows all four averages and **Scored / Coverage**. Moving the hybrid slider recomputes averages and order without re-fetching vendor history. Unavailable tickers are omitted from averages, not scored zero, and an incomplete-coverage warning appears. CSV export is available. This is not an actual sector-index return or complete sector-strength survey.

### Simultaneous sector rankings

In **Discover by sector**, choose **All sectors (66 stocks)** and click **Scan all sectors**. The page displays a leader overview plus rankings for all 11 curated sectors in two columns simultaneously. Scores use the same live adjusted-daily-close signal engine; the Momentum/Recovery slider and ranking-method selector rerank all 11 tables without new data requests. The full scan is on-demand rather than automatic because 66 individual vendor requests may be slow or rate-limited. Failed symbols and differing price dates are disclosed, and a CSV export includes the sector for every scored ticker. A single-sector scanning option remains.

### Curated sector discovery

Choose among **11 curated sectors** on the simplified homepage, then click **Scan selected sector** to score **six representative US-listed stocks** in that sector using the same adjusted daily close calculations as the main stock page. Rank by Momentum, Recovery, Standard Hybrid, or the current Custom Hybrid slider weighting. Results can be exported as CSV. The scanner shows data dates, records failed symbols, and explicitly warns when the stocks' latest adjusted-close dates differ.

**Coverage is not exhaustive**; sector assignments are manually curated and illustrative, rather than independently verified or point-in-time GICS membership. This is not a complete US-market screen, and the highest score is not a prediction or investment recommendation. Scores are cached by the app and vendor; rerun the scan to refresh the snapshot.

### Session watchlists

Visitors can save up to **12 tickers per Streamlit browser session** on the home page. Use **Save to watchlist** to add the selected ticker, **View** to switch the analysis ticker, **Remove** to delete it, and **Refresh watchlist scores** to fetch recent adjusted-close scores for saved tickers. The table ranks the saved symbols by the current custom Hybrid mix and supports CSV export. This is session memory only: no login, persistent storage, cross-device sync, or price alerts. Watchlist scores are refreshed only on request; moving the weight slider recomputes the blend without downloading quotes.

Use the sidebar **Advanced research** toggle for the original historical views, market data, watchlists and company research tools. Daily adjusted signals require 127 valid closes.

## Homepage navigation refresh

The default screen keeps the ticker search, Momentum and Recovery readings, fixed 60/40 Hybrid, and adjustable Custom Hybrid in view. Historical score trends and adjusted-close prices sit in a collapsed **Score history and price chart** expander. Below the main stock analysis, three tabs group secondary workflows: **Compare stocks**, **Discover by sector**, and **My watchlist**. These are presentation changes only: the standard score definitions, custom slider, manually curated sector sample, session-only watchlist and research limitations are unchanged. Advanced research remains accessible through the sidebar toggle.

## Features

- Strategy overview with historic Adaptive Alpha vs SPY results.
- Benchmark results from 1,000 randomized portfolios.
- Stock Research Agent with vendor market-data snapshots; optional conversational AI using a visitor-supplied OpenAI API key.
- Explicit methodology limitations and bias disclosures.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Visit https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy from GitHub**.
3. Select **mayukh29-dev/adaptive-alpha**, branch **main**, main file **app.py**.
4. Deploy and use the actual URL assigned by Streamlit.

## Accelerated Advanced Research: reproducibility before prediction

Advanced Research now includes a **Research Validation** page. Run `research/v10_model_review.py` locally against your expanding, rolling-36 and rolling-60 V10 output folders, then upload the generated `v10_model_review/review_summary.json` in the Streamlit **Research Validation** page. The upload is a session view, not a published model or a server-side history archive.

The lab distinguishes **2021–2022 validation-period results** from **previously consulted 2023-onward research results**, provides any available recovery rolling-60 stock-concentration analysis, and shows an explicit evidence checklist. Parsing a report does **not** approve a model for live prediction. The public prediction interface remains gated on data integrity, truly independent forward/holdout evidence, the full historical universe audit, and V10-feature/inference parity.

**Accelerated execution plan (planning target, not guarantee):**
1. Reconcile historical price outliers, dividends/splits, universe membership, and data provenance; finish V10 experiment comparisons and concentration review.
2. Produce frozen versioned research artifacts with reproducible run settings, strategy monthly returns, audit log, and benchmark comparisons.
3. Integrate only validated artifacts into the advanced backtesting terminal; package inference separately and test feature parity.
4. Conduct external-user QA, vendor failure handling, secure deployment, performance checks and paper-forward monitoring.

Do not publish historical CAGR from the retrospectively selected universe as proof of predictive skill, or enable Buy/Hold/Sell labels until independent evidence warrants it. Price data and the locally generated V10 outputs are NOT in this GitHub repository.

## V10 research audit tools: price integrity and sector attribution

The repository includes two **offline research audit programs** that use the same local price master/history and V10 outputs (none of these data files is stored on GitHub). The price audit flags, but does **not automatically fix**, unusual daily adjusted-price movements. The sector audit reconciles original portfolio stock contributions to monthly net strategy returns and aggregates gross contributions by retrospectively assigned sector.

From your `adaptive_alpha_v8_2` working folder, place scripts from `research/` alongside the existing local `backtest_v82.py` (because these scripts import that local module). Ensure `history/`, `data/master_110.csv`, `v10_rolling_60/recovery_monthly.csv` and `v10_rolling_60/recovery_attribution/stock_month_contributions.csv` exist.

```powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_price_integrity.py" -OutFile ".\\v10_price_integrity.py"
Invoke-WebRequest "$root/research/v10_sector_attribution.py" -OutFile ".\\v10_sector_attribution.py"
python .\\v10_price_integrity.py --master data/master_110.csv --history history --output v10_integrity_audit --threshold 0.30
python .\\v10_sector_attribution.py --master data/master_110.csv --monthly v10_rolling_60/recovery_monthly.csv --contributions v10_rolling_60/recovery_attribution/stock_month_contributions.csv --output v10_sector_attribution --split test --cost-bps 10
```

Review `v10_integrity_audit/price_anomalies_to_review.csv` and `price_coverage.csv`; every flagged return needs an independently checked source and corporate-action disposition, even if ultimately genuine. Do not fill missing prices or rewrite extreme movements without documentation. The sector script fails on missing securities, missing months, wrong holdings counts, or unreconciled portfolio returns. It produces monthly, annual and aggregate **additive percentage-point contributions**, not actual sector-index performance or investable sector returns. Historical sector membership and the retrospective universe still require independent auditing.

## V10 sector-matched benchmark experiment

Use `research/v10_matched_benchmark.py` to compare Recovery rolling-60 against **three matched controls**: the existing V10 simple Recovery rule on exactly the same months; 500 seeded random portfolios (2 signal-date eligible stocks per retrospective sector); and an all-eligible-stock basket equal-weighted across 11 sectors. SPY is also included. Random controls use the same monthly dates, sector starting weights and turnover-cost formula, **but not equal realized turnover**. The all-eligible sector basket holds more stocks and is only a broader exposure baseline.

The benchmark program uses `v10_walkforward.features_for_panel` to enforce the same signal-date eligibility features as the model, matches the model's `n_eligible` values and fails on unobserved future closes (rather than survivorship-filtering stocks). Results are *provisional* due to historical price anomalies, retrospective universe and sector assignment, and a previously consulted 2023+ evaluation period.

From the local `adaptive_alpha_v8_2` directory where `backtest_v82.py`, `v10_walkforward.py`, `history/`, and `data/master_110.csv` are already present:

```powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_matched_benchmark.py" -OutFile ".\\v10_matched_benchmark.py"
python .\\v10_matched_benchmark.py --source v10_rolling_60 --split test --simulations 500 --seed 2026 --cost-bps 10
```

**Important cost-comparison correction (2026-11-30):** Earlier versions of this script applied a new `--cost-bps` value only to newly simulated random portfolios and the equal-sector basket, while Recovery ML and its simple rule retained their originally stored 10-bps returns. **Those earlier 25-bps outputs were not comparable.** The updated script requires `<source>/evaluation.json` to check the recorded fee (`--source-cost-bps`, default 10) and algebraically reprices stored Recovery ML and simple rule monthly returns by their recorded turnover; simulated controls use the same requested modeled transaction cost. This is a transaction-fee sensitivity analysis, **not** a full refit, reselection, spread/slippage sensitivity or independent strategy validation.

For a consistent 25-bps fee comparison, re-download the script from main and rerun:

```powershell
python .\\v10_matched_benchmark.py --source v10_rolling_60 --split test --simulations 500 --seed 2026 --source-cost-bps 10 --cost-bps 25 --output v10_matched_cost25_corrected
```

Inspect `v10_matched_benchmarks/benchmark_summary.json`, `random_sector_portfolios.csv`, and `eligible_sector_basket_monthly.csv`. **Do not compare these results with external benchmarks from different dates or claim statistical significance solely from the percentage of randomized simulations beaten.** The underlying price audit must be completed before headline claims.

## Safe forward-history refresh (separate from V10 historical research)

Historical local files must be in \`history/TICKER.csv\` with exactly \`date,adj_close\` columns, matching \`backtest_v82.load_prices\`. To refresh after the original November 13, 2026 cutoff, use \`research/refresh_v10_history.py\`. This script **does not modify history/**. It stages Yahoo Finance adjusted-close extensions and refuses to promote until all 108 files (SPY and the 107 research stocks) pass overlap, schema, finite/positive price, date, and latest-calendar checks. An overlap change greater than 0.5% blocks staging and requires manual verification of splits/dividends or vendor revisions; smaller changes are recorded in the manifest and existing historical values are preserved.

Run from your local \`adaptive_alpha_v8_2\` working directory:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/refresh_v10_history.py" -OutFile ".\refresh_v10_history.py"

# Downloads recent vendor closes to a NEW staging directory. Does NOT alter history/.
python .\refresh_v10_history.py --history history --master data/master_110.csv --staging v10_refresh_staging

# Inspect staging report and any blocked ticker before promoting.
Get-Content .\v10_refresh_staging\manifest.json

# Only if manifest has READY_FOR_REVIEW, promote into a DIFFERENT directory:
python .\refresh_v10_history.py --apply --history history --master data/master_110.csv --staging v10_refresh_staging --target forward_history

# Use separate refreshed inputs for prospective monitoring. Never edit historical history/.
python .\v10_forward.py snapshot --history forward_history
\`\`\`

**Do not use the new forward_history as a silently revised historical backtest.** Vendor adjusted-close revisions can change past observations; overlaps beyond tolerance must be adjudicated independently rather than relaxed or ignored. Partial downloads do not get promoted. Every stage requires a new directory; after blocked downloads, retain its manifest for the audit and choose a fresh \`--staging\` name for another attempt. The safety gate can block because of vendor rate limits, unavailable tickers, or inconsistent market calendars. Missing stock quotes, delisting cash flows, and point-in-time security membership still need separate treatment. There is no independent exchange-licensed or third-party timestamp attestation.

### Uniform-factor price-revision investigation (22 blocked symbols)

The December 2026 Yahoo re-download revealed 22 of 108 stocks with >0.5% differences on all 86 overlapping dates. A separate ratio diagnostic found *near-constant new/old scale factors* for each. This strongly suggests a provider adjustment-scale shift (possibly cumulative dividends) but does not verify any split or dividend independently. The original staged extension remains blocked.

The separate \`research/stage_v10_rebased_forward.py\` builds **a complete independent candidate** by downloading all 108 symbols, estimating a constant per-stock factor from the overlap, applying that factor to each stock's entire old series and then appending the new provider observations. This prevents joining two different adjusted-price scales at the November 13 boundary. Every proposed factor and splice return is recorded. Irregular adjustments, >5% factors, missing symbols, or inconsistent last dates fail closed. It **does not modify** \`history/\` and requires explicit provisional-data acknowledgement before promotion. Factor uniformity is not evidence that the vendor's adjustments or original historical inputs were independently verified. Do not approve the output for headline performance claims.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/refresh_v10_history.py" -OutFile ".\refresh_v10_history.py"
Invoke-WebRequest "$root/research/diagnose_v10_revisions.py" -OutFile ".\diagnose_v10_revisions.py"
Invoke-WebRequest "$root/research/stage_v10_rebased_forward.py" -OutFile ".\stage_v10_rebased_forward.py"

# Independent staging; does not touch the original history or the earlier stages
python .\stage_v10_rebased_forward.py --history history --master data/master_110.csv --staging v10_rebase_staging

# Examine manifest.json and especially largest factors and splice returns.
Import-Csv .\v10_revision_diagnostics.csv | Sort-Object median_revision_pct

# ONLY AFTER manually reviewing the complete candidate:
python .\stage_v10_rebased_forward.py --apply --history history --master data/master_110.csv --staging v10_rebase_staging --target forward_history_provisional --acknowledge-provisional-data
\`\`\`

The output remains marked **PROVISIONAL_CORPORATE_ACTIONS_UNVERIFIED**. It is suitable for engineering checks only pending more rigorous market-data verification. No earlier forward snapshots can be re-created or changed with revised adjusted prices. If the staging directory already exists, use a new name; never overwrite the evidence.

### Forward versus original V10 implementation parity

Before recording any month-end V10 snapshot, run the **historical audit only** using the already available provisional dataset. This audits feature causality, original V10 eligible training rows, mature 21-session excess-return labels, rolling-60 training boundaries, fitted ridge coefficients, eligible-stock predicted returns, and top-two-per-sector selections. It does not write to the forward prediction ledger or create backdated signals.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_forward_parity.py" -OutFile ".\v10_forward_parity.py"
python .\v10_forward_parity.py --history forward_history_provisional --master data/master_110.csv --asof 2026-10-30 --output v10_parity_audit.json
\`\`\`

The expected output is \`PASS_REFERENCE_IMPLEMENTATION_PARITY\` with zero differing training rows, close numerical agreement on predictions, and matching selected holdings. If it errors, investigate; **do not** relax thresholds or label the model validated. This test compares two implementations using the same adjusted-price source; it does not audit price accuracy or prove investment performance.

### Operational preflight before month-end recording

The read-only gate \`research/v10_snapshot_preflight.py\` checks (a) complete 107-stock+SPY universe and latest closes, (b) date freshness, (c) a weekday business-month-end session, (d) **after 18:00 New York local time** on that session, (e) a complete 108-symbol provisional provenance manifest, matching master path, and matching candidate file SHA256 hashes, (f) no duplicate/chronologically out-of-order hash-verified snapshots, (g) original V10 feature eligibility and mature 21-session labels. It returns nonzero exit code 2 for BLOCKED. This is an operational gate, **not** an independent audit of historical split/dividend adjustments or a NYSE exchange-calendar certification.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_snapshot_preflight.py" -OutFile ".\v10_snapshot_preflight.py"
Invoke-WebRequest "$root/research/v10_forward_operator.py" -OutFile ".\v10_forward_operator.py"
Invoke-WebRequest "$root/research/v10_forward.py" -OutFile ".\v10_forward.py"

# Run in local adaptive_alpha_v8_2 directory.
python .\v10_snapshot_preflight.py --history forward_history_provisional
# Default operator mode DOES NOT RECORD; runs the full gate only.
python .\v10_forward_operator.py --history forward_history_provisional
# Run ONLY after all gates pass on the applicable month-end, and after
# verifying that these prices come from a newly reviewed data snapshot:
python .\v10_forward_operator.py --history forward_history_provisional --record
\`\`\`

**Important:** The December 4, 2026 price dataset will correctly fail the month-end gate. The existing price manifest is version-specific: appending prices to it changes file hashes and causes provenance checks to fail. A future month-end requires an entirely new reviewed price dataset **with a new manifest**. Neither the operator runner nor the current repository automatically downloads new histories or copies the user's private local data to GitHub. No scheduled task or durable external timestamping has been activated. To make this unattended later, first implement and test a versioned month-end refresh, trusted NYSE calendar, failure notifications, external storage, and host scheduling. Do not turn off the provenance check to get a green result.

### Versioned forward price refresh (provisional, review-gated)

The new \`research/v10_versioned_refresh.py\` provides a non-destructive, **versioned** refresh process. Each version has a unique \`forward_version_manifest.json\` recording 108 parent/candidate SHA256 hashes, per-ticker new sessions, rebasing factors, overlap residuals and splice-boundary returns, parent-manifest hash, source/master paths, and last SPY session. The preflight now understands both the original \`provisional_rebase_manifest.json\` and this new versioned format. **Never edit an existing dataset version.**

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_versioned_refresh.py" -OutFile ".\v10_versioned_refresh.py"
Invoke-WebRequest "$root/research/v10_snapshot_preflight.py" -OutFile ".\v10_snapshot_preflight.py"

# Offline, read-only integrity verification of the December 4 parent:
python .\v10_versioned_refresh.py verify --parent forward_history_provisional

# Once *new market sessions exist*, create a new stage, never overwrite:
python .\v10_versioned_refresh.py stage --parent forward_history_provisional --staging v10_refresh_stage_dec_01

# Review the 108-symbol manifest; independent corporate-action checking is required.
# Explicit promotion into a new, unused directory only after human review:
python .\v10_versioned_refresh.py promote --parent forward_history_provisional --staging v10_refresh_stage_dec_01 --target forward_history_versions/v10_dec_candidate_01 --reviewed-corporate-actions

# Dry-run full preflight on this new dataset:
python .\v10_forward_operator.py --history forward_history_versions/v10_dec_candidate_01
\`\`\`

A complete monthly price refresh remains subject to independent dividends/splits reconciliation and US exchange-calendar checks. This code **does not** schedule jobs, send notifications, verify corporate actions independently, or provide external timestamps. Never create a supposed historical prospective snapshot by backfilling an earlier month-end date. If provider adjustments exceed bounds or a ticker lacks data, the stage becomes BLOCKED and promotion fails.

### NYSE-aware V10 data-refresh gating

\`research/v10_nyse_calendar.py\` uses \`pandas_market_calendars\` to determine actual NYSE sessions, holidays, scheduled early closes and the last NYSE trading session of each month. A two-hour safety buffer after the **scheduled** close must elapse before the pipeline considers a session completed. The price refresh checks the calendar before any provider call, and rejects data dated after the last completed eligible session. Both the read-only preflight and the direct \`v10_forward.py snapshot\` command use the exchange-calendar month-end gate; the pre-existing weekday-only check is no longer the recording authority.

\`\`\`powershell
python -m pip install pandas_market_calendars
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_nyse_calendar.py" -OutFile ".\v10_nyse_calendar.py"
Invoke-WebRequest "$root/research/v10_versioned_refresh.py" -OutFile ".\v10_versioned_refresh.py"
Invoke-WebRequest "$root/research/v10_snapshot_preflight.py" -OutFile ".\v10_snapshot_preflight.py"
Invoke-WebRequest "$root/research/v10_forward.py" -OutFile ".\v10_forward.py"

# Read-only timetable. No provider or ledger mutation:
python .\v10_nyse_calendar.py --parent-spy-date 2026-12-04
# Safe trial: if NYSE has no newer completed session, no network call or stage:
python .\v10_versioned_refresh.py stage --parent forward_history_provisional --staging v10_refresh_stage_dec_02
# Immutable recording remains opt-in, and blocked for non-month-end:
python .\v10_forward_operator.py --history forward_history_provisional
\`\`\`

The calendar is a published **schedule**, not a live exchange status or a verified vendor settlement feed. Unschedulable emergency closures require independent review. No scheduler, data refresh automation, remote tamper-proof timestamp, or price-quality certification is activated yet; external corporate action reconciliation remains outstanding. Staging and promotion remain manual.

### Read-only scheduled NYSE monitoring

\`research/v10_refresh_monitor.py\` is a passive monitor to run from an OS scheduler. It verifies all 108 parent CSVs against their manifest and checks whether the NYSE has completed another session using the published exchange calendar. It creates a new timestamped JSON in \`v10_monitoring_logs/\` on every invocation. Exit codes are \`0\` (nothing due), \`3\` (new session due; operator review), \`2\` (error requiring investigation). An error cannot silently become an OK status. It does **not** call the price vendor, change price files, create snapshots, or send external alerts.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_refresh_monitor.py" -OutFile ".\v10_refresh_monitor.py"

python .\v10_refresh_monitor.py --parent forward_history_provisional --report-dir v10_monitoring_logs
$LASTEXITCODE
Get-ChildItem .\v10_monitoring_logs\*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
\`\`\`

For regular use, Windows Task Scheduler can later run this read-only command with the correct working directory and Python executable; the task is **not installed or enabled** by these repository changes. OS scheduling and notification delivery remain separate opt-in setup steps. An unattended snapshot should not be enabled until the review/refresh process has trustworthy versioning, remote audit evidence, and market-data reconciliation.

### Optional Windows read-only monitor scheduling

The script \`research/v10_monitor_task.ps1\` provides an explicit-opt-in Windows Task Scheduler configuration. **Downloading it does not install anything.** Running with no options prints help; \`-RunOnce\` tests it; \`-Install\` creates a task that runs the read-only monitor every six hours (configurable \`-EveryHours\`), using the invoking PC's local clock and resolved Python executable. The actual eligibility is determined by the NYSE calendar and two-hour post-close buffer, not by the computer clock alone. \`-Status\` shows the task's next run and recent report, and \`-Remove\` unregisters it without deleting archived reports.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_monitor_task.ps1" -OutFile ".\v10_monitor_task.ps1"

# Safe, local one-shot test (does not install)
powershell -NoProfile -ExecutionPolicy Bypass -File .\v10_monitor_task.ps1 -RunOnce

# Explicit opt-in to local scheduling:
powershell -NoProfile -ExecutionPolicy Bypass -File .\v10_monitor_task.ps1 -Install -EveryHours 6
powershell -NoProfile -ExecutionPolicy Bypass -File .\v10_monitor_task.ps1 -Status

# To stop it:
powershell -NoProfile -ExecutionPolicy Bypass -File .\v10_monitor_task.ps1 -Remove
\`\`\`

Use the same Windows account that owns the project and verify that \`python.exe\` is the intended interpreter. Windows may require elevated permissions or an unlocked session depending on Task Scheduler policies. The scheduled task does not modify datasets, download prices, create snapshots, or email anyone. \`LastTaskResult=3\` means **action needed**, not a Python crash; \`2\` means a monitor error. All reports are stored locally under \`v10_monitoring_logs/\`. The user must choose an alert delivery method before remote notifications can be added.

### Public Research Status for every Streamlit visitor

The **Research Status** page is present in both simplified and advanced navigation. By default it displays **No public monitoring snapshot has been published**; it never reads the owner's local Windows paths. When \`public/monitor_status.json\` is intentionally committed to the deployed repository, every visitor sees the same versioned public status, recorded/published UTC times, 108-symbol coverage, and data staleness warnings. The dashboard never computes V10 Buy/Hold/Sell decisions or shows unvalidated forecasts as recommendations.

A local monitor **does not** automatically publish its private logs. For a manual sanitized candidate, from the Windows project directory:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/public_monitor.py" -OutFile ".\public_monitor.py"

# Your latest saved report is a local path, not a public URL.
$report = Get-ChildItem ".\v10_monitoring_logs\v10_monitor_*.json" |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
python .\public_monitor.py --monitor-report $report.FullName --output ".\public_monitor_candidate.json"
Get-Content ".\public_monitor_candidate.json" -Raw
\`\`\`

Review the JSON (it contains only allowlisted status, timestamp, session dates, coverage and SHA256; it excludes usernames, paths, ticker prices, model coefficients, and secret tokens). To publish, explicitly commit its contents to \`public/monitor_status.json\` in GitHub main, then allow Streamlit to redeploy. The local exporter refuses to overwrite an existing public candidate. **Publishing is manual; data displayed to visitors may be stale and is not independently audited.** We should only add authenticated automated publication after deciding who owns the publication account, its permissions, and a secure credential store. Never commit the original \`v10_monitoring_logs/\` directory to a public repository.

### Investment decision readiness: research gates before actionable advice

The dashboard's **Research Status → Investment decision readiness** section now tracks prerequisites for any future decision system. The separate \`decision_readiness.py\` module is intentionally fail-closed: it **never** authorizes a Buy/Hold/Sell label or automated trading. The required evidence includes independently reconciled price events, point-in-time universe and sectors, independently reviewed holdout, at least 24 matured monthly prospective signals, realistic implementation costs versus benchmarks, and risk/suitability review. The 24-month observation threshold is only a minimum evidence duration, not evidence of skill or a guarantee.

This is not a brokerage system or an investment recommendation. The existing \`prediction.py\` candidate labels and V10 research portfolio are different experimental models; neither has met these gates. No future trade or final decision policy should be enabled solely by updating an attestation flag. A genuine decision engine will additionally require verified investor-specific state for Hold/Sell, a documented, independently reviewed policy, permissioning, and robust forward evaluation.

### AA-QMR-001 — controlled six-arm comparison (development only)

The experiment retains six named arms: original Momentum, frozen V10 Recovery, original Hybrid; and new Quality Momentum, Quality Recovery, Adaptive Ensemble. The **first runnable stage** compares the three pre-existing V10 monthly strategy returns, without refitting or rewriting them, and leaves the three challengers unavailable pending independently auditable point-in-time financial data and historical universe membership. The previously viewed 2023+ results are development evidence, not a newly untouched holdout.

On Windows, in the directory holding the existing V10 results (typically \`adaptive_alpha_v8_2\`), download the comparison script then run:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_qmr_001_compare.py" -OutFile ".\aa_qmr_001_compare.py"

# Confirm you have the preserved original files:
Get-ChildItem ".\v10_rolling_60" -Name

python .\aa_qmr_001_compare.py --source ".\v10_rolling_60" --split validation --cost-bps 25 --output ".\aa_qmr_001_validation.json"
python .\aa_qmr_001_compare.py --source ".\v10_rolling_60" --split test --cost-bps 25 --output ".\aa_qmr_001_consulted_test.json"
\`\`\`

Each input directory must contain \`evaluation.json\`, \`momentum_monthly.csv\`, \`recovery_monthly.csv\`, and \`hybrid_monthly.csv\`. The comparison checks identical signal/rebalance dates and benchmark returns, rejects malformed outcomes or cost metadata, and reprices each portfolio to 25 bps of **turnover-dependent reference costs**. It reports CAGR, mean monthly SPY-relative return, drawdown, turnover and winning-month fraction. Repricing alone does not model bid/ask spreads, slippage or future knowledge. Output uses exclusive create; choose a new filename for repeated experiments. Missing or incorrect inputs fail without fabricating results.

The illustrative research priorities (Quality 26%, Momentum 26%, Recovery 22%, Risk 26%) are recorded for subsequent feature-comparison preregistration; they are not capital allocations. The provenance gate intentionally rejects challenger return files until we have specified and audited point-in-time accounting, look-ahead-safe publication dates, survivorship/delistings, and price events. The **frozen forward V10 protocol and ledger stay untouched**.

### AA-TREND-001 — micro-adjust evaluation before retuning

The first change toward reliable trend reading is a **separate, read-only forward accuracy audit**, not modifying the frozen models. \`research/aa_trend_001_forward_audit.py\` reads existing hash-verified V10 month-end paper snapshots and their 21-NYSE-session matured outcomes. It measures stock-vs-SPY *excess-return sign* accuracy, an always-positive/always-negative diagnostic, a per-month majority-label reference, forecast MAE and zero-excess MAE. It explicitly counts flat labels and rejects invalid/mismatched or hash-broken observations. Correlated stocks inside one month are not independent evidence; exploratory per-month averages should not be treated as a statistically validated edge.

The original V10 model, training, predictions and forward ledger **are not changed**. When no matured forward outcomes exist (as expected before the first eligible December 2026 snapshot has matured), the report says \`NOT_ENOUGH_FORWARD_EVIDENCE\`, not 50% or a fabricated accuracy statistic. The default minimum 12 matured monthly snapshots is only a *diagnostic sample floor*; decision readiness remains subject to the separate more demanding 24-month prospective gate and independent reviews.

From the Windows experiment folder, with the original scripts already present:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_trend_001_forward_audit.py" -OutFile ".\aa_trend_001_forward_audit.py"

python .\aa_trend_001_forward_audit.py --ledger ".\v10_forward_ledger" --output ".\aa_trend_001_forward_audit.json"
\`\`\`

For newly designed **5- and 63-session** tests, record separate predictions up front under a new versioned protocol, then compare only after each maturity date; never backfill missing short- or long-horizon predictions using their known outcomes. Add entry thresholds, confidence/abstention calibration, or factor-weight tuning only after this no-change audit and after preregistering comparable prospective controls.

### Decision Research v0.1 — public experimental ticker readout

The public **Stock Scores** page now also renders a **technical-only experimental research suggestion** from \`decision_research.py\` using the **unaltered** original 60/40 Momentum/Recovery technical score. Possible labels are \`BUY CANDIDATE\`, \`HOLD / WATCH\`, \`AVOID CANDIDATE\`, or \`INSUFFICIENT_EVIDENCE\`; these are research hypotheses, **not** authorized investment advice or executed trades. The separately frozen **V10 Recovery** model and forward ledger remain unchanged.

The preset, unvalidated decision rules are recorded in code: BUY candidate for standard hybrid ≥70, momentum ≥60, recovery ≥55, 63-session trailing return >0; AVOID candidate when hybrid <40, momentum <45 and 63-session return <0; otherwise HOLD/WATCH. Historical annualized volatility ≥65% or drawdown ≤−45% overrides either with HOLD/WATCH. Invalid, stale (>5 calendar days) or inconsistent inputs yield no candidate at all. No quality/valuation/holdings information is inferred. The interactive custom Hybrid slider changes **only** its displayed score, never these fixed experiment rules.

**Next requirement:** A separate historical as-of replay of exactly these frozen v0.1 decision rules, followed by prospective logging and a benchmark comparison including risk, turnover, coverage, and the correctness of each Buy/Hold/Avoid outcome. The codebase does not claim that these rules are accurate, and the independent decision-readiness gate continues to forbid production Buy/Hold/Sell authorizations.

### AA-DECISION-001 — replay the EXACT public decision policy

\`research/aa_decision_001_replay.py\` calls \`decision_research.classify\` (the same technical-only policy displayed by Streamlit) using only adjusted closes available through each historical monthly signal. It evaluates classifications against **21 following trading sessions**, with SPY-relative price returns and a separate next-session-close-to-maturity paper return adjusted for 25 bps of round-trip reference costs. It separates BUY candidates, HOLD/WATCH, AVOID candidates, and insufficient evidence; it reports each group's accuracy/positive excess share, mean excess return, paper return, and classification coverage. HOLD/WATCH is not automatically counted as a correctly predicted directional trade. Missing outcomes for an as-of-eligible stock raise an audit error, rather than silently selecting survivors.

Requires the user's own local \`backtest_v82.py\`, \`data/master_110.csv\` and audited local \`history\` price directory; those bulk files are not distributed in this repository. Run from the root of the local \`adaptive_alpha_v8_2\` folder:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_decision_001_replay.py" -OutFile ".\aa_decision_001_replay.py"
Invoke-WebRequest "$root/decision_research.py" -OutFile ".\decision_research.py"
Invoke-WebRequest "$root/signals.py" -OutFile ".\signals.py"

python .\aa_decision_001_replay.py --master ".\data\master_110.csv" --history ".\history" --split validation --cost-bps 25 --output ".\aa_decision_001_validation.json"
python .\aa_decision_001_replay.py --master ".\data\master_110.csv" --history ".\history" --split test --cost-bps 25 --output ".\aa_decision_001_consulted_test.json"
\`\`\`

**Strict limits:** 2021–2022 and 2023+ historical periods have been consulted and are not genuinely untouched validation. Historical constituent membership, sectors, corporate actions and provider-adjusted prices are not point-in-time certified. Signal-date closes are not assumed tradeable: the optional per-stock paper illustration enters at the *next* session close; there is no funded portfolio, broker execution, position sizing, taxes or fill/slippage simulator. The replay **does not update thresholds**, validate Buy/Hold/Sell policy, or touch frozen V10. All outputs are exclusively newly created files.

### Decision Engine v0.2 — actual predictive-model integration, without invented forecasts

The **Stock Scores** page now includes a separate, source-selectable **Predictive decision research v0.2** panel. The existing technical-only v0.1 candidate remains available independently. \`decision_predictive_v02.py\` bridges to two *distinct* previously built research prediction sources:

1. **Legacy three-strategy excess-ridge-1.0** via the existing \`prediction.py\`: reads a real \`models/predictive_model.json\` artifact generated by \`research/train_predictor.py\`, checks its model/signal versions, feature order, 21-session SPY-excess-return target, all three per-strategy descriptive research gates, complete finite inputs and freshness. Computes the existing Momentum, Recovery, and Hybrid forecasts using their trained ridge coefficients. **New, unvalidated v0.2 research policy** gives Buy candidate only if all 3 forecasts >=+2 percentage points of expected SPY excess, Avoid only if all <=−2 pp, else Hold/Watch. Extreme technical volatility/drawdown suppresses directional candidates. These are experimental comparison labels, not validated recommendations.

2. **Frozen Recovery V10 monthly** via \`research/v10_forward.py\`: reads a hash-verified, non-backfilled monthly observation published *explicitly* at \`public/v10_forward/snapshots/YYYY-MM-DD.json\`. It displays that snapshot's already-recorded per-ticker Recovery-only forecast for the same signal date. V10 is NOT the legacy Recovery ridge model and is NOT a continuously updating daily predictor. A snapshot for an older session is not repurposed as today's signal. Any missing/unverified/wrong-date snapshot produces no prediction.

**Current deployment caveat:** the repository did **not** have \`models/predictive_model.json\` when v0.2 was implemented, and no frozen V10 snapshot has been published in \`public/v10_forward/snapshots\`. Consequently the v0.2 UI must show **Prediction unavailable** unless real reviewed artifacts are deliberately published; the new code does not auto-train, synthesize or silently promote research gate failures. Local \`predictive_output/predictive_model.json\` is not equivalent to an approved public deployment. Avoid publishing it without checking its training policy, test results, provenance and unintended sensitive data. This approach keeps the source models and frozen V10 ledger untouched.

**Next validation step:** compare exact v0.2 predictions to v0.1 on matched signal dates / tickers, using training-period-complete features and known-as-of artifacts. Previously examined 2021–2026 backtests are development evidence only. Public predictive Buy/Hold/Avoid classifications must remain research-only until independent prospective verification and existing readiness requirements are satisfied.

### AA-PREDICT-002 — experimental predictive formula redesign

This new, **separate** experiment compares eight monthly walk-forward prediction arms on the same eligible tickers and signal dates: re-trained v1 Momentum/Recovery/Hybrid ridge benchmarks; v2 Momentum (multi-horizon, SPY-relative, acceleration, trend/volatility), v2 Recovery (rebound, drawdown/stabilization, SPY-relative/volatility), and v2 Hybrid with (a) ridge return regression, (b) penalized binary logistic classification, and (c) month-centered return ranking. It does **not** overwrite v1 formulas, old trained files, current v0.1/v0.2 decision rules, or frozen V10.

Each historical model is refit using only the previous **60 signal months**, after a **24 matured-month** minimum. A training example's full 21-session future label must mature on or before the prediction date. The same 201-session feature-complete as-of eligibility is applied to all eight arms. Signal-date eligible names missing future prices raise an error instead of disappearing from evaluation. Logistic probabilities are **not calibrated** and rank scores are **not** returns. Fixed, provisional research candidate thresholds are ±2 percentage points for regression, 55%/45% for direction, and top/bottom quintile for ranking. No trading simulation or calibrated costs is claimed.

Run on your Windows laptop, in your original local \`adaptive_alpha_v8_2\` directory containing \`backtest_v82.py\`, \`data/master_110.csv\`, and the \`history\` folder:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_002.py" -OutFile ".\aa_predict_002.py"
Invoke-WebRequest "$root/signals.py" -OutFile ".\signals.py"

python .\aa_predict_002.py --master ".\data/master_110.csv" --history ".\history" --split validation --output ".\aa_predict_002_validation.json"
python .\aa_predict_002.py --master ".\data/master_110.csv" --history ".\history" --split test --output ".\aa_predict_002_consulted_test.json"
\`\`\`

The outputs give monthly rank IC, top/bottom 21-session SPY-relative spread, direction accuracy for classification and regression, forecast MAE versus a zero-excess-return baseline for regression, candidate coverage and Buy/Hold/Avoid group outcomes. Compare each v2 arm against the **re-trained** v1 benchmark *within this experiment*; historical v1 artifacts or V10 portfolio results are not automatically matched controls. All consulted 2021–2026 evidence remains **development-only** due to retrospective universe bias and repeated research exposure. Actual future market evidence, realistic costs and portfolio-level testing must follow before publishing trustworthy investment decisions.

### AA-PREDICT-003 — stability, concentration and market-regime diagnosis

After AA-PREDICT-002 has produced **both complete JSON files**, run the **read-only diagnostic** in \`research/aa_predict_003_diagnostics.py\`. It compares five predefined arms (original retrained Hybrid ridge, new Recovery ridge, Hybrid ridge, Hybrid logistic direction, and Hybrid rank) on matched historical months. It reports positive Rank-IC/spread month fractions, median and early-vs-late consistency, exploratory three-month block uncertainty bands, sensitivity to removing the largest 10% of monthly spreads by absolute magnitude, and matched-month Buy-minus-Avoid separation. Optional SPY market regimes are defined from **past**, as-of signal-date 63-session SPY returns: ≥+5% uptrend, ≤−5% downtrend, otherwise sideways; no future market regimes enter the labels. Results are descriptive **only**—we must not optimize these conditional analyses and claim an untouched holdout.

PowerShell from the Windows experiment directory:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_003_diagnostics.py" -OutFile ".\aa_predict_003_diagnostics.py"

python .\aa_predict_003_diagnostics.py --validation ".\aa_predict_002_validation.json" --test ".\aa_predict_002_consulted_test.json" --history ".\history" --output ".\aa_predict_003_diagnostics.json"
\`\`\`

Both AA-PREDICT-002 JSON files must contain their \`monthly\` arrays (the compact console summary alone will not work). The tool hashes inputs, rejects date, missing-label and as-of training mismatches, does **not** refit or modify models, and provides no live trading authorization.

### AA-PREDICT-004 — stock-level decision reliability, sector and paper-portfolio audit

A separate non-production research comparison of the fixed AA-PREDICT-002 model objectives, trained on the same prior matured 21-session labels with a 60-month trailing window. The audit assesses retrained v1 Hybrid Ridge, v2 Recovery Ridge, v2 Hybrid Ridge, v2 Hybrid Direction, v2 Hybrid Ranking, and a new fixed **Ranking + Direction agreement policy**. The agreement policy outputs a directional candidate only where both independently trained models call the same BUY or AVOID; all other names get HOLD. This candidate policy was designed after observing older results and is **exploratory only**.

From your Windows \`adaptive_alpha_v8_2\` folder with \`backtest_v82.py\`, \`signals.py\`, \`history\`, and \`data/master_110.csv\`:

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_002.py" -OutFile ".\aa_predict_002.py"
Invoke-WebRequest "$root/research/aa_predict_004_audit.py" -OutFile ".\aa_predict_004_audit.py"

python .\aa_predict_004_audit.py --split validation --output ".\aa_predict_004_validation.json"
python .\aa_predict_004_audit.py --split test --output ".\aa_predict_004_consulted_test.json"
\`\`\`

Each JSON includes per-stock/ticker/sector/signal-date model outputs and 21-session realized SPY excess return, signal classification coverage, matched-month Buy-minus-Avoid spreads, sector concentration, and an **illustrative monthly long-only equal-weight BUY basket** priced at next-session close and rebalanced at the next signal's next-session close. Empty BUY months hold zero-return cash. Round-trip turnover charges are approximated via 25bps per unit absolute weight turnover, but no bid/ask, tax, impact or audit of actual obtainable fills; benchmarks are not transaction-cost matched. Signal accuracy uses the separate 21-session signal-to-maturity horizon; the portfolio uses nonoverlapping next-close to next-close intervals. These must never be conflated. The script refuses to ignore missing prices for signal-eligible stocks.

The 2021–2022 and previously consulted 2023+ splits are **development-only and not independent holdouts**. The retrospectively selected universe is not point-in-time certified. Neither these experiments nor original V10 allow actionable recommendations. No current dashboard classifications or frozen V10 snapshots are updated.

### AA-PREDICT-005 — portfolio robustness and signal attribution

This read-only audit uses the **full** output files from AA-PREDICT-004 (\`aa_predict_004_validation.json\` and \`aa_predict_004_consulted_test.json\`), plus the original price history. It does **not** re-train or change the six model/decision arms. It produces:
- Exact stock-month matching for Hybrid Direction, Hybrid Ranking, and the fixed Agreement policy, including how many Direction BUYs the agreement rule actually removes. Identical portfolios are checked from selections, not inferred from rounded CAGR.
- Sector Buy counts and most frequently selected tickers, for all six arms.
- Portfolio-scenario analysis for v1 Hybrid Ridge, v2 Recovery Ridge, v2 Hybrid Ridge, and v2 Hybrid Ranking. Test 0/25/50/100 bps turnover cost versus (i) equal-stock, (ii) equal-sector, and (iii) equal-stock with each sector capped at 25% and excess held as 0%-return cash. These are **not** calibrated optimal weights.
- Worst next-close-to-next-close paper months and a transparent but **uncompounded** gross ticker-contribution table. Max drawdown is measured from the starting $1 equity path. The audit checks exact equal-stock, 25bps parity against the unchanged AA-PREDICT-004 results and raises an error on missing execution-period prices.

From the original Windows project directory:

\`\`\`powershell
cd "$HOME\Downloads\adaptive_alpha_v8_2"
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_005_robustness.py" -OutFile ".\aa_predict_005_robustness.py"

python .\aa_predict_005_robustness.py --validation ".\aa_predict_004_validation.json" --test ".\aa_predict_004_consulted_test.json" --history ".\history" --master ".\data\master_110.csv" --output ".\aa_predict_005_robustness.json"
\`\`\`

The full report can be large; the console displays cost-by-weighting annualized returns and sector/overlap diagnostics. It remains **exploratory development-only research on previously inspected dates and retrospectively selected stocks**, not a realistic investable record. Frozen V10 and the deployed dashboard remain unchanged.

### AA-PREDICT-006 — as-of market and optional macro-regime attribution

This research-only diagnostic reads the COMPLETE \`aa_predict_005_robustness.json\` and checks whether its fixed monthly 25bps equal-stock paper portfolio returns (original Hybrid Ridge, new Recovery Ridge, Hybrid Ridge, and Hybrid Ranking) vary by **signal-date-known** conditions. It does **not** change any scoring formulas, refit models, modify the public decision engine, or touch frozen V10.

Fixed market regimes: trailing 63-session SPY price return ≥+5% / ≤−5% / otherwise sideways; as-of trailing 21-session annualized SPY volatility ≥25% high; and a retrospective-sector **dispersion proxy**, the standard deviation of trailing 21-session mean returns across sectors (≥8 percentage points high). These variables use only prices dated on or before the signal. The report compares monthly net returns and monthly SPY excess, class sample sizes, fraction beating SPY, worst months, and grouped entry-year returns. This is **descriptive**, not an independent test of a macro model.

PowerShell from the historical backtest folder:

\`\`\`powershell
cd "$HOME\Downloads\adaptive_alpha_v8_2"
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_006_regimes.py" -OutFile ".\aa_predict_006_regimes.py"
python .\aa_predict_006_regimes.py --audit ".\aa_predict_005_robustness.json" --history ".\history" --master ".\data\master_110.csv" --output ".\aa_predict_006_regimes.json"
\`\`\`

**Optional CPI and policy-rate classification:** supply \`--macro ".\macro_available.csv"\` containing the exact columns \`available_date,cpi_yoy_pct,policy_rate_pct\`. The \`available_date\` must be the **actual historical publication/availability date** of each reported value, **not** its observation month or a retrospective revised release date. If inflation or policy-rate data are missing or unverified, do not invent a time series; the report marks inflation and policy regimes \`UNAVAILABLE\`. Duplicated availability dates fail rather than silently select conflicting values. High inflation means published CPI year-over-year ≥5%, and tightening means the latest published policy rate increased ≥1 percentage point over the rate known six calendar months earlier. For rigor, verify rates, CPI release timestamps and vintage sources before using those fields.

The 2020 COVID crash is **not** in the 2021–2026 portfolio evaluation. Results cannot establish that COVID or Fed decisions caused any gains or losses. Previously consulted periods, retrospective stock universe and sector assignments, small samples, and multiple inspected hypotheses make these diagnostics exploratory only. No production decision or trading authorization.

### AA-PREDICT-007 — as-of stock risk and macro evidence audit

Development-only, **read-only** AA-PREDICT-007 uses AA-PREDICT-004's complete stock-level predictions (both splits), AA-PREDICT-005's full robustness file, AA-PREDICT-006's full regime file, and the original historic adjusted closes. Every source is SHA-256 linked to its predecessor; mismatch fails closed. No re-training, model optimization, public decision changes, or V10 modifications.

Stock-level as-of risk = trailing 63-session annualized closing-return standard deviation, with a fixed exploratory **80%** threshold. Four transparent 25bps turnover-cost paper policies: (1) unchanged equal-stock BUY, (2) each holding capped at 10% with remaining capital in zero-return cash, (3) exclude >/=80% volatility Buy names and equal-weight survivors, and (4) both rules. The script audits exact parity of the unchanged baseline to AA-005 and each monthly AA-006 return. These thresholds were selected after inspecting performance, so any apparent improvement would be retrospective exploratory evidence, **not** predictive confirmation. The AA-006 inflation/policy categories are compared descriptively if AA-006 was run with historically availability-dated macro data. Otherwise macro results explicitly remain \`UNAVAILABLE\`.

Run from your local Windows historical research folder:

\`\`\`powershell
cd "$HOME\Downloads\adaptive_alpha_v8_2"
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/aa_predict_005_robustness.py" -OutFile ".\aa_predict_005_robustness.py"
Invoke-WebRequest "$root/research/aa_predict_006_regimes.py" -OutFile ".\aa_predict_006_regimes.py"
Invoke-WebRequest "$root/research/aa_predict_007_macro_risk.py" -OutFile ".\aa_predict_007_macro_risk.py"
python .\aa_predict_007_macro_risk.py --validation ".\aa_predict_004_validation.json" --test ".\aa_predict_004_consulted_test.json" --audit-005 ".\aa_predict_005_robustness.json" --audit-006 ".\aa_predict_006_regimes.json" --output ".\aa_predict_007_macro_risk.json"
\`\`\`

Optional verified inflation/interest-rate extension: prepare \`macro_available.csv\` with historically published \`available_date,cpi_yoy_pct,policy_rate_pct\` values and rerun AA-PREDICT-006 with \`--macro ".\macro_available.csv"\` and **new** output filename \`aa_predict_006_macro_verified.json\`. Then pass \`--audit-006 ".\aa_predict_006_macro_verified.json"\` to AA-PREDICT-007 with a new output name. Never substitute observation dates for availability dates or claim verified data without checking historical releases.

The result is not a causal macroeconomic test or a statistically independent holdout. Existing retrospective universe, stock price quality, execution, taxes, market impact, historical regime selection, and low sample size remain concerns.

## Frozen Recovery V10 forward-monitoring research

Advanced Research → **Forward Monitoring** displays an experimental frozen protocol and accepts a manually uploaded **matured-outcome report**. The Streamlit deployment never trains V10, creates live forecasts, or persists ledgers. The existing homepage scores and existing \`prediction.py\` remain independent, and Buy/Hold/Sell labels are not authorized by these observations.

The offline \`research/v10_forward.py\` uses the 107-stock retrospective master and locally stored adjusted-price history with the original V10 feature engineer and ridge fit. Frozen experiment settings are 60 calendar months of label-mature monthly training observations, 24-month minimum, 7 Recovery features, ridge alpha 50, 21-session forward excess-return label relative to SPY, two selections per sector, and reference turnover fee 25 bps. The master and training-source code hashes, model coefficients, signal date, availability date and all eligible forecasts are captured in an immutable, hash-verified local file. No backdated snapshot creation is allowed: the historical price panel must be no more than 7 calendar days old and not future-dated; only one snapshot per month is permitted. **These local hashes are not independently timestamped or third-party attested.**

Run from \`$HOME\Downloads\adaptive_alpha_v8_2\` where \`backtest_v82.py\`, \`v10_walkforward.py\`, \`signals.py\`, \`data/master_110.csv\`, and fresh \`history/\` price files already exist.

\`\`\`powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/research/v10_forward.py" -OutFile ".\v10_forward.py"

# Optional: first inspect whether your local price panel is current.
python .\v10_forward.py snapshot

# Run on a later date, only after the 21-session outcome horizon matures.
python .\v10_forward.py settle

# Reporting can be run at any time; an empty report is not proof of skill.
python .\v10_forward.py report --report-file v10_forward_monitoring_report.json
\`\`\`

**Monthly timing gate:** The forward snapshot CLI now rejects a non-business-month-end price date (for example December 4, 2026). This prevents an interim observation from being mistaken for the V10 end-of-month signal. The gate uses an ordinary weekday business-month-end approximation, not a complete NYSE holiday calendar, so exchange-holiday month-ends require a reviewed calendar adjustment. A complete 108-symbol December 4 price panel is suitable for provisional engineering checks, but not for recording the first comparable December monthly snapshot.

The model retrains at each **new monthly snapshot** under a fixed, frozen training policy (same features/hyperparameters); this is not one permanently fixed coefficient vector. Outcomes cannot be settled from an incomplete data panel, and the script fails on missing terminal prices rather than silently excluding losing securities. Reports contain rank IC, forecast-vs-zero-baseline MAE, and average realized excess return among the 22 selected ML and rule-control names, not an executable return series or CAGR. Store \`v10_forward_ledger/\` outside publicly shared GitHub repositories; it may contain proprietary observations. Upload \`v10_forward_monitoring_report.json\` to the **Forward Monitoring** dashboard only after confirming it was generated from genuine pre-outcome snapshots.

**Operational limitations / next tasks:** Establish independent recording timestamps and an append-only shared archive, verify actual historical stock membership and price adjustments, test feature parity against full V10 backtests, define execution-aware portfolio P&L, and conduct a substantial forward evaluation before calling the model validated. There is no automated scheduling or server-side persistence yet. Do not simulate a historical date and call it forward performance.

## Research and disclosure

The historical performance (2016-08-01 to 2026-11-13) is an **unaudited price-only proxy**, not a historical replay of production Adaptive Alpha V7 fundamentals. The 109-stock universe was selected retrospectively, introducing survivorship/selection bias. Some benchmark return outliers and vendor adjusted prices remain to be audited. No point-in-time fundamentals were used. Execution and transaction costs are approximate.

The Research Agent uses Yahoo Finance vendor snapshots. Its free mode answers only snapshot-supported factual questions. AI interpretation is optional and requires the viewer's own API key; never commit a key to this public repository. No financial advice.

## Development

The beta originated in a separate branch of the Insight Agent project and has been copied to this dedicated repository.

## Unified signals and predictive research (new development track)

The public dashboard now uses `signals.py` as the **single scoring source** for live Momentum, Recovery and Hybrid. Historical V8.2 results visible under Strategy Benchmarks are **legacy** and NOT comparable to `signals.py` until the unified backtest is run.

- `signals.py`: versioned, fully historical-data-only signal calculations.
- `prediction.py`: linear ridge model inference and research classification.
- `research/backtest_shared_v1.py`: matching unified v1.0 backtest.
- `research/train_predictor.py`: fixed chronological train/validation/heldout evaluation for 21-trading-day **excess return relative to SPY**.
- `tests/test_unified_signals.py`: unit tests for live/backtest consistency and look-ahead safety.

### Run training locally (your history files are not on GitHub)

In PowerShell, from `$HOME\Downloads\adaptive_alpha_v8_2`:

```powershell
$root = "https://raw.githubusercontent.com/mayukh29-dev/adaptive-alpha/main"
Invoke-WebRequest "$root/signals.py" -OutFile ".\signals.py"
Invoke-WebRequest "$root/prediction.py" -OutFile ".\prediction.py"
Invoke-WebRequest "$root/research/train_predictor.py" -OutFile ".\train_predictor.py"
Invoke-WebRequest "$root/research/backtest_shared_v1.py" -OutFile ".\backtest_shared_v1.py"

python .\train_predictor.py --exclude-tickers NWE CHRD NCMI
python .\backtest_shared_v1.py --exclude-tickers NWE CHRD NCMI
```

The backtest intentionally stops on unreviewed price moves. Do not suppress data audit errors just to obtain performance claims. The training outputs `predictive_output/evaluation.json` and `predictive_output/predictive_model.json`. The Streamlit app requires the latter at `models/predictive_model.json` to display predictions; without it, no Buy/Hold/Sell labels will be produced. Only publish after inspecting results, data quality and the holdout report.

The model trains on labels ending by 2020, validates on 2021–2022, and tests on 2023 onward, with 21-trading-session label maturity at split edges. It never uses future labels to form training features, but the retrospective universe bias remains. A passing descriptive research gate is not a significance test or a trading recommendation. **Do not describe forecasts as reliable until independent out-of-sample testing and price integrity checks succeed.**
