# Adding more stock datasets

The demo application's dataset list shows every `.csv` file in
`data/stock_data` (`list_datasets` in `demo/server/datasets.py`). If you set
`PORTFOLIO_DATA_DIR`, the application reads that folder instead
(`demo/server/app.py`), but the download script below still saves to
`data/stock_data`. There are two ways to add a dataset:

- **Download one of the built-in stock lists.** In the project's environment
  variables, set `PORTFOLIO_OPT_DATASET` to `dow30`, `sp100` or `sp500`. Then
  open a new session and run `scripts/download_data.py`, which is the AMP's
  Download Stock Data step. It saves daily closing prices from Yahoo Finance
  to `data/stock_data/<name>.csv`.
- **Add your own prices.** Put a CSV file in `data/stock_data` in the same
  format: dates in the first column, then one column of daily prices per
  ticker. The file name, without `.csv`, is the name the list shows.

Then reload the application's page in the browser. The page asks the server
for the list each time it loads, so the application does not need a restart.
