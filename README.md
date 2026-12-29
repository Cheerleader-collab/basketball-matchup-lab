# Basketball Matchup Lab

Deploy app.py and requirements.txt to Streamlit Community Cloud from a GitHub repository. No local installation needed.

1. Create a GitHub repository and upload these files.
2. Visit https://share.streamlit.io and create an app from the repository, selecting app.py.
3. Run a scan or backtest in the sidebar league selector and workspace tabs.

Data comes from ESPN's public scoreboard endpoint, which is unofficial and may change or limit requests. NCAA uses group 50 (Division I); coverage must be verified. Dates are UTC. Historical scans make one request per day and can take several minutes. Errors are reported. Data is cached for 15 minutes per app instance. No persistent storage, odds, spreads, injuries, or automated alerts are included. Predictions are a baseline, not calibrated betting probabilities. Backtests exclude same-day results. The daily scan uses only dates before the target date; historical games on the target date are not predicted once final. Head-to-head counts use the selected lookback only. No guarantees of accuracy.
