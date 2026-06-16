"""
equity_momentum_trading.py

Systemic Quantitative Equity Trading System
-------------------------------------------
This script implements a complete end-to-end simulation of a systemic momentum trading strategy on NSE equities.
It includes:
1. Synthetic daily NSE Bhavcopy generator (Data Pipeline).
2. Risk-adjusted momentum feature calculation (Exponential Regression slope * R^2).
3. Portfolio signal ranking and Volatility-based position sizing (ATR-based).
4. Backtester with dynamic exit rules (Trailing Stop Loss and Rank-based Exit).
5. Mock Order Management System (OMS) interacting with a mock Zerodha Kite API.

Author: Surya Prasad
"""

import numpy as np
import pandas as pd
import math
from scipy.stats import linregress
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# ==============================================================================
# 1. DATA PIPELINE: SYNTHETIC BHAVCOPY GENERATOR
# ==============================================================================

class NSEDataPipeline:
    """
    Simulates downloading and ingesting daily NSE Bhavcopy files.
    Generates synthetic price data for a stock universe.
    """
    def __init__(self, tickers, start_date, num_days=500):
        self.tickers = tickers
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.num_days = num_days
        self.dates = self._generate_trading_days()
        self.price_history = self._generate_synthetic_prices()

    def _generate_trading_days(self):
        """Generates list of datetime objects excluding weekends."""
        dates = []
        current = self.start_date
        while len(dates) < self.num_days:
            if current.weekday() < 5:  # Mon-Fri
                dates.append(current)
            current += timedelta(days=1)
        return dates

    def _generate_synthetic_prices(self):
        """
        Simulates geometric Brownian motion for the stocks with varying drifts
        to create distinct momentum profiles.
        """
        history = {ticker: [] for ticker in self.tickers}
        
        # Give different drift properties to tickers to simulate real stock behaviors
        # Some are strong uptrend, some are sideways, some are downtrend
        drifts = {
            "RELIANCE": 0.12, "TCS": 0.08, "INFY": -0.05, "HDFCBANK": 0.15,
            "ICICIBANK": 0.18, "BHARTIAIRTEL": 0.22, "LT": 0.10, "ITC": 0.05,
            "SBIN": -0.02, "HUL": 0.04
        }
        volatilities = {ticker: np.random.uniform(0.15, 0.30) for ticker in self.tickers}
        current_prices = {
            "RELIANCE": 2400.0, "TCS": 3300.0, "INFY": 1500.0, "HDFCBANK": 1600.0,
            "ICICIBANK": 850.0, "BHARTIAIRTEL": 750.0, "LT": 2100.0, "ITC": 380.0,
            "SBIN": 550.0, "HUL": 2500.0
        }

        dt = 1/252  # Daily steps

        for date in self.dates:
            for ticker in self.tickers:
                mu = drifts[ticker]
                sigma = volatilities[ticker]
                price = current_prices[ticker]
                
                # Geometric Brownian Motion step
                shock = np.random.normal(0, 1)
                price_change_pct = (mu * dt) + (sigma * np.sqrt(dt) * shock)
                new_price = max(price * (1 + price_change_pct), 1.0)
                
                # High, Low, Open, Volume generation
                daily_range = price * sigma * np.sqrt(dt) * np.random.uniform(0.8, 1.8)
                o_pct = np.random.uniform(-0.005, 0.005)
                open_p = price * (1 + o_pct)
                high_p = max(open_p, new_price) + (daily_range * 0.5)
                low_p = min(open_p, new_price) - (daily_range * 0.5)
                volume = int(np.random.lognormal(14, 0.8))

                history[ticker].append({
                    "TIMESTAMP": date,
                    "SYMBOL": ticker,
                    "OPEN": round(open_p, 2),
                    "HIGH": round(high_p, 2),
                    "LOW": round(low_p, 2),
                    "CLOSE": round(new_price, 2),
                    "VOLUME": volume
                })
                current_prices[ticker] = new_price
        
        # Format into a dict of DataFrames mapped by date
        bhavcopies = {}
        for i, date in enumerate(self.dates):
            daily_rows = []
            for ticker in self.tickers:
                daily_rows.append(history[ticker][i])
            bhavcopies[date] = pd.DataFrame(daily_rows)
            
        return bhavcopies

    def get_bhavcopy_for_date(self, date):
        """Simulates reading the NSE Bhavcopy CSV file for a specific day."""
        return self.price_history.get(date, None)


# ==============================================================================
# 2. FEATURE ENGINEERING: RISK-ADJUSTED MOMENTUM
# ==============================================================================

def compute_risk_adjusted_momentum(prices, window=90):
    """
    Computes risk-adjusted momentum score.
    Method:
      1. Fit a linear regression to the natural log of prices over the window.
      2. The momentum coefficient is the annualized slope: exponent(slope * 252) - 1.
      3. Risk adjustment: Multiply the annualized slope by the coefficient of 
         determination (R^2) of the regression. This penalizes high volatility 
         and inconsistent trends.
    """
    if len(prices) < window:
        return 0.0
    
    y = np.log(prices[-window:])
    x = np.arange(len(y))
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    # Annualize the slope
    annualized_slope = math.exp(slope * 252) - 1
    
    # R-squared value
    r_squared = r_value ** 2
    
    # Risk-Adjusted Momentum = Annualized Slope * R-squared
    score = annualized_slope * r_squared
    return score

def compute_atr(df, window=14):
    """Computes Average True Range (ATR) for volatility-based sizing and stops."""
    high = df['HIGH']
    low = df['LOW']
    close = df['CLOSE']
    
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()
    return atr


# ==============================================================================
# 3. BACKTEST ENGINE & OMS
# ==============================================================================

class MockKiteConnect:
    """Mock class mimicking the Zerodha Kite Connect API."""
    def __init__(self):
        self.order_book = []
        self.order_id_counter = 100000

    def place_order(self, variety, exchange, tradingsymbol, transaction_type, quantity, product, order_type, price=None):
        self.order_id_counter += 1
        order_id = str(self.order_id_counter)
        order = {
            "order_id": order_id,
            "tradingsymbol": tradingsymbol,
            "transaction_type": transaction_type,
            "quantity": quantity,
            "product": product,
            "order_type": order_type,
            "price": price,
            "status": "COMPLETE",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.order_book.append(order)
        return order_id


class OrderManagementSystem:
    """
    Translates portfolio target weights into active trade executions
    and tracks actual holdings.
    """
    def __init__(self, kite_client):
        self.kite = kite_client
        self.holdings = {}  # {ticker: {"qty": q, "entry_price": p, "max_price": p}}

    def rebalance(self, target_portfolio, current_prices, cash):
        """
        Executes orders to match target portfolio weights.
        target_portfolio: dict {ticker: target_weight}
        current_prices: dict {ticker: price}
        """
        orders_placed = []
        portfolio_value = cash + sum(self.holdings[t]["qty"] * current_prices[t] for t in self.holdings)
        
        # 1. Determine target value per stock
        target_allocations = {t: target_portfolio.get(t, 0.0) * portfolio_value for t in set(self.holdings.keys()) | set(target_portfolio.keys())}
        
        # 2. Sell first to free up cash
        for ticker, target_value in target_allocations.items():
            current_qty = self.holdings.get(ticker, {}).get("qty", 0)
            current_val = current_qty * current_prices[ticker]
            
            if current_val > target_value:
                # We need to reduce exposure or liquidate
                target_qty = int(target_value // current_prices[ticker])
                qty_to_sell = current_qty - target_qty
                
                if qty_to_sell > 0:
                    order_id = self.kite.place_order(
                        variety="regular", exchange="NSE", tradingsymbol=ticker,
                        transaction_type="SELL", quantity=qty_to_sell,
                        product="MIS", order_type="MARKET"
                    )
                    orders_placed.append((ticker, "SELL", qty_to_sell, order_id))
                    
                    if target_qty == 0:
                        del self.holdings[ticker]
                    else:
                        self.holdings[ticker]["qty"] = target_qty

        # Update available cash after sales (simplistic)
        for ticker, act, qty, _ in orders_placed:
            cash += qty * current_prices[ticker]

        # 3. Buy to build up weights
        for ticker, target_value in target_allocations.items():
            current_qty = self.holdings.get(ticker, {}).get("qty", 0)
            current_val = current_qty * current_prices[ticker]
            
            if target_value > current_val:
                cash_to_spend = target_value - current_val
                if cash_to_spend > cash:
                    cash_to_spend = cash  # Cap by available cash
                
                qty_to_buy = int(cash_to_spend // current_prices[ticker])
                if qty_to_buy > 0:
                    order_id = self.kite.place_order(
                        variety="regular", exchange="NSE", tradingsymbol=ticker,
                        transaction_type="BUY", quantity=qty_to_buy,
                        product="MIS", order_type="MARKET"
                    )
                    orders_placed.append((ticker, "BUY", qty_to_buy, order_id))
                    cash -= qty_to_buy * current_prices[ticker]
                    
                    if ticker in self.holdings:
                        # Average out price
                        total_qty = self.holdings[ticker]["qty"] + qty_to_buy
                        avg_price = ((self.holdings[ticker]["qty"] * self.holdings[ticker]["entry_price"]) + 
                                     (qty_to_buy * current_prices[ticker])) / total_qty
                        self.holdings[ticker]["qty"] = total_qty
                        self.holdings[ticker]["entry_price"] = avg_price
                        self.holdings[ticker]["max_price"] = max(self.holdings[ticker]["max_price"], current_prices[ticker])
                    else:
                        self.holdings[ticker] = {
                            "qty": qty_to_buy,
                            "entry_price": current_prices[ticker],
                            "max_price": current_prices[ticker]
                        }
                        
        return orders_placed, cash


# ==============================================================================
# 4. BACKTEST EXECUTION ENGINE
# ==============================================================================

class MomentumBacktester:
    def __init__(self, pipeline, initial_capital=1000000.0):
        self.pipeline = pipeline
        self.capital = initial_capital
        self.portfolio_value_history = []
        self.kite = MockKiteConnect()
        self.oms = OrderManagementSystem(self.kite)
        
        # Parameters
        self.momentum_window = 90
        self.portfolio_size = 3
        self.rebalance_period = 10  # Days
        self.stop_loss_pct = 0.08  # 8% hard trailing stop
        
    def run(self):
        dates = self.pipeline.dates
        data_buffers = {t: [] for t in self.pipeline.tickers}
        atr_buffers = {t: [] for t in self.pipeline.tickers}
        
        cash = self.capital
        days_since_rebalance = 0
        
        print("Starting Backtest execution loop...\n")
        
        for idx, date in enumerate(dates):
            bhavcopy = self.pipeline.get_bhavcopy_for_date(date)
            
            # Update data buffers for indicator computation
            current_prices = {}
            for _, row in bhavcopy.iterrows():
                ticker = row["SYMBOL"]
                data_buffers[ticker].append(row["CLOSE"])
                current_prices[ticker] = row["CLOSE"]
                
            # Need enough data window to start calculating momentum
            if idx < self.momentum_window:
                self.portfolio_value_history.append((date, cash))
                continue
                
            # 1. MONITOR ACTIVE HOLDINGS FOR EXIT RULES (TRAILING STOP LOSS)
            active_tickers = list(self.oms.holdings.keys())
            stop_exits = []
            
            for ticker in active_tickers:
                holding = self.oms.holdings[ticker]
                current_p = current_prices[ticker]
                
                # Update peak observed price for trailing stop
                holding["max_price"] = max(holding["max_price"], current_p)
                
                # Check trailing stop-loss condition
                stop_threshold = holding["max_price"] * (1 - self.stop_loss_pct)
                if current_p < stop_threshold:
                    # Trailing Stop Triggered!
                    qty = holding["qty"]
                    order_id = self.kite.place_order(
                        "regular", "NSE", ticker, "SELL", qty, "MIS", "MARKET"
                    )
                    cash += qty * current_p
                    stop_exits.append((ticker, qty, current_p))
                    del self.oms.holdings[ticker]
            
            if stop_exits:
                print(f"[{date.strftime('%Y-%m-%d')}] STOP-LOSS EXITS TRIGGERED:")
                for ticker, qty, p in stop_exits:
                    print(f"  - Liquidated {qty} shares of {ticker} at {p:.2f}")

            # 2. PERIODIC REBALANCING & SIGNAL RANKING
            days_since_rebalance += 1
            if days_since_rebalance >= self.rebalance_period:
                days_since_rebalance = 0
                
                # Calculate momentum scores for all stocks
                scores = {}
                for ticker in self.pipeline.tickers:
                    prices = data_buffers[ticker]
                    scores[ticker] = compute_risk_adjusted_momentum(prices, self.momentum_window)
                
                # Filter tickers with positive momentum and rank them
                valid_scores = {t: s for t, s in scores.items() if s > 0}
                ranked_tickers = sorted(valid_scores.items(), key=lambda item: item[1], reverse=True)
                
                # Choose top N stocks
                target_tickers = [t for t, score in ranked_tickers[:self.portfolio_size]]
                
                # Calculate weights using simple equal weighting of chosen portfolio
                target_portfolio = {}
                if target_tickers:
                    weight = 1.0 / len(target_tickers)
                    for t in target_tickers:
                        target_portfolio[t] = weight
                
                # Execute rebalancing through OMS
                orders, cash = self.oms.rebalance(target_portfolio, current_prices, cash)
                
                if orders:
                    print(f"[{date.strftime('%Y-%m-%d')}] OMS PORTFOLIO REBALANCING:")
                    for ticker, act, qty, oid in orders:
                        print(f"  - Order {oid}: {act} {qty} shares of {ticker} at {current_prices[ticker]:.2f}")
                        
            # Track daily portfolio value
            current_portfolio_value = cash + sum(holding["qty"] * current_prices[t] for t, holding in self.oms.holdings.items())
            self.portfolio_value_history.append((date, current_portfolio_value))
            
        print("\nBacktest complete.")
        self.capital = current_portfolio_value
        self._print_backtest_metrics()

    def _print_backtest_metrics(self):
        """Computes and prints final performance metrics."""
        df = pd.DataFrame(self.portfolio_value_history, columns=["Date", "Value"])
        df.set_index("Date", inplace=True)
        
        # Calculate daily returns
        df["Return"] = df["Value"].pct_change()
        
        total_return = (df["Value"].iloc[-1] / df["Value"].iloc[0]) - 1
        annualized_return = (1 + total_return) ** (252 / len(df)) - 1
        
        # Risk free rate assumption (e.g. 6% in India)
        daily_rf = 0.06 / 252
        excess_returns = df["Return"].dropna() - daily_rf
        
        sharpe_ratio = np.sqrt(252) * (excess_returns.mean() / excess_returns.std()) if excess_returns.std() != 0 else 0
        
        # Drawdowns
        df["Peak"] = df["Value"].cummax()
        df["Drawdown"] = (df["Value"] - df["Peak"]) / df["Peak"]
        max_drawdown = df["Drawdown"].min()
        
        print("\n" + "="*50)
        print("      MOMENTUM SYSTEM PERFORMANCE METRICS")
        print("="*50)
        print(f"Initial Capital      : INR {df['Value'].iloc[0]:,.2f}")
        print(f"Final Portfolio Value: INR {df['Value'].iloc[-1]:,.2f}")
        print(f"Cumulative Return    : {total_return * 100:.2f}%")
        print(f"Annualized Return    : {annualized_return * 100:.2f}%")
        print(f"Sharpe Ratio (Rf=6%) : {sharpe_ratio:.2f}")
        print(f"Max Portfolio Drawdown: {max_drawdown * 100:.2f}%")
        print("="*50 + "\n")


# ==============================================================================
# MAIN TEST DRIVER
# ==============================================================================

if __name__ == "__main__":
    print("--- SYSTEMIC QUANTITATIVE EQUITY TRADING SYSTEM ---")
    tickers = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "BHARTIAIRTEL", "LT", "ITC", "SBIN", "HUL"]
    
    # Initialize Pipeline (approx 2 years of daily data)
    pipeline = NSEDataPipeline(tickers, start_date="2024-01-01", num_days=400)
    
    # Initialize Backtester
    backtester = MomentumBacktester(pipeline, initial_capital=1000000.0)
    
    # Run Backtest
    backtester.run()
