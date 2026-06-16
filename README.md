# Equity Momentum Trading

This project simulates a systematic equity momentum strategy for NSE stocks.

It includes:
- synthetic daily bhavcopy-style price generation
- risk-adjusted momentum scoring using regression slope and `R^2`
- volatility-aware position sizing with ATR
- ranking and rebalancing logic for a top-stock portfolio
- a mock order management layer that mimics trade execution

The code is designed as a portfolio-style demo of a quantitative trading workflow from data generation to execution logic.

## How to run

```bash
cd equity-momentum-trading
python3 equity_momentum_trading.py
```

## How to test

- The script already generates synthetic NSE-style price data in memory.
- Running the file will start a backtest on a sample universe of large-cap tickers.
- At the end, it prints portfolio statistics such as return, Sharpe ratio, and drawdown.
- If you want to test a smaller run, edit the `num_days` value in the `__main__` block near the bottom of the file.
