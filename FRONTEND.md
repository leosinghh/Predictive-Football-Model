# Football Forecast Lab
The deployed app loads data/forecast_snapshot.json.gz.b64 on startup. It requires no manual CSV upload or external data connection. The snapshot contains derived model forecasts for 6,862 ordered team matchups, not raw historical records. Built as of 2026-12-18 from research run 50179906116, 91,086 completed matches in 19 leagues. It includes calibrated V0.3 outcome estimates and independent V0.2 Poisson goal rates. Saudi coverage is missing. No live fixture, live match or live bookmaker feed is connected. The market outperformed V0.3 and the forecast should not be used as evidence of betting profitability.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Training dependencies are deliberately separate from the hosted application. The web dashboard only uses the precomputed snapshot.

Rebuild the snapshot after acquiring and auditing fresh results:
    pip install -r requirements-training.txt
    python build_snapshot.py output/matches.csv --as-of YYYY-MM-DD
    gzip -n -c forecast_snapshot.json | base64 -w0 > data/forecast_snapshot.json.gz.b64

The as-of date must be after the available completed match dates. The app displays snapshot date and each league's last recorded result. The dated snapshot is not a subscription to live data.
