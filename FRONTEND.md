# Football Forecast Lab
Run locally from the repository root:
```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```
Upload matches.csv from the GitHub Actions research archive, or use the data collection button. The match forecast tab uses the V0.2 statistical goal model. The historical research tab shows actual V0.3 evaluation metrics and optionally imports V0.3 predictions. The V0.3 classifier is not connected to future-match inference yet. No live feed or deployed public endpoint exists. Streamlit Community Cloud can deploy app.py if you connect the repository and configure dependencies; local launch is the supported first step. Forecasts are experimental, not validated betting recommendations.
