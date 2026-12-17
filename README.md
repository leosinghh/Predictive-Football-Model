# Football forecasting — acquisition v0.1
Run in an internet-enabled terminal:

    python -m pip install -r requirements.txt
    python collect.py

This requests 165 European season files (11 leagues, 2012/13–2026/27), eight worldwide archives and one candidate Saudi file. Current season archives are incomplete by definition. The Saudi path/schema is provisional and requires verification; failures are recorded. Use --refresh to re-fetch files. Raw files, provenance, hashes, missing source errors, conflicts and league coverage are retained. No paid APIs are used. No fabricated match rows are included.

Sources: https://football-data.co.uk/data.php ; https://football-data.co.uk/all_new_data.php ; https://github.com/AbdulmajeedSalmeen/saudi-pro-league-analyzer . Review source terms before redistributing data. Historical bookmaker columns are preserved, not assumed to be available pre-match; do not use closing odds for earlier forecasts. No xG or historical in-play odds coverage is promised. The data must be audited before training, including season completeness, date parsing, team aliases, odds availability and historical feature timing. Network downloads could not be executed in the authoring environment.

## v0.2 baseline and research backtest
After collecting and auditing actual data, run:

    python -m unittest -v
    python backtest.py --test-start 2025-01-01

Outputs predictions.csv, market_comparison.csv, forecast_metrics.csv and simulation_metrics.csv under output/backtest. The model is a fixed, shrunk, exponentially decayed venue-specific scoring baseline, not a fitted Dixon-Coles or machine learning model. It uses only earlier dates. The market comparison uses Bet365 columns when present, not average or closing odds as substitutes. Historical odds timestamps remain unverified; returns are hypothetical and do not establish executable value. The default 5% estimated EV threshold is illustrative, not optimized. Multiple correlated observations per match are possible; no portfolio or staking simulation is claimed. Tests use synthetic fixtures only and are not training data. No real dataset was downloaded due to DNS/network restrictions.
