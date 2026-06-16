# Beginner's Guide & Walkthrough: Quant & ML Resume Projects

Welcome to Quantitative Finance! If you are new to this field, this guide is designed for you. It explains the financial concepts, mathematical formulas, and coding details of your two projects using simple language, concrete examples, and analogies.

---

## Part 0: Key Financial Concepts for Beginners

Before diving into the projects, let's establish the basic building blocks:

*   **Stock (Equity)**: A tiny piece of ownership in a company (e.g., RELIANCE or TCS). Its price moves up and down daily based on supply and demand.
*   **Bhavcopy**: The word "Bhav" means rate or price in Hindi. A *Bhavcopy* is a daily report released by Indian stock exchanges (like the National Stock Exchange - NSE) listing the Open, High, Low, Close, and trading Volume of every single stock for that day.
*   **Volatility**: A measure of how wild the price swings of a stock are. 
    *   *Low Volatility*: A stock that moves slowly and steadily (like a train).
    *   *High Volatility*: A stock that jumps up and down erratically (like a roller coaster).
*   **Derivatives**: Financial contracts whose value "derives" from an underlying asset (like a stock). An **Option** is the most common derivative.
*   **Option (Calls and Puts)**: A contract that gives you a right (but not an obligation) to buy or sell a stock at a fixed price within a certain timeframe.
    *   *Analogy*: Imagine you buy a discount coupon for ₹50 that lets you buy a video game for ₹1,000 next month (this is a **Call Option** with a **Strike Price** of ₹1,000). 
    *   If the game's market price jumps to ₹1,500, your coupon is highly valuable! You can buy the game for ₹1,000 and sell it for ₹1,500, making a net profit.
    *   If the game's market price drops to ₹800, your coupon is useless (you can just buy the game in the store for ₹800). You let the coupon expire, losing only the ₹50 you paid for it.
*   **Strike Price ($K$)**: The pre-agreed price in the option contract (e.g., the ₹1,000 price in the coupon example).
*   **Spot Price ($S$)**: The current market price of the stock right now (e.g., the ₹1,500 or ₹800 price of the game).

---

## Project 1: Systemic Quantitative Equity Trading System
**Target File**: [`equity_momentum_trading.py`](file:///Users/suryaprasad/Downloads/Intern%20Season/Personal%20Projects/equity_momentum_trading.py)

### 1. What is this project?
This project is an automated trading system. It downloads daily stock prices (Bhavcopy data), identifies which stocks are trending upwards (momentum), decides how much of each stock to buy based on risk, and automatically places mock orders while protecting capital using exit rules.

```mermaid
graph TD
    A[Daily NSE Bhavcopy Ingestion] --> B[Calculate Risk-Adjusted Momentum]
    B --> C[Rank Stocks & Select Top 3]
    C --> D[Determine Target Portfolio Weights]
    D --> E[Order Management System rebalances]
    E --> F[Execute Trades via Zerodha Kite API]
    F --> G[Monitor Portfolio for Stop-Loss Exits]
```

### 2. Core Concepts Explained Simply

#### A. Momentum (The "Trend is Your Friend" Concept)
If a stock has been rising steadily for the past few months, it has upward momentum, and it is likely to continue rising in the short term. The goal of this strategy is to buy the strongest trending stocks and hold them until the trend weakens.

#### B. Risk-Adjusted Momentum (How we measure the trend)
Instead of just checking which stock went up the most (which is noisy and easily fooled by one random lucky day), we use a statistics method: **Exponential Regression**.
1. We take the closing prices of a stock for the last 90 days and calculate their natural logs (log prices allow us to compare a ₹100 stock to a ₹3,000 stock fairly).
2. We draw a straight line of best fit through these 90 points.
3. The **Slope** ($\beta$) of this line tells us the rate of growth. We multiply it to annualize it (e.g., a slope of 0.001 daily becomes $\approx 25\%$ annualized growth).
4. The **R-squared ($R^2$)** score tells us *how closely* the actual prices stayed to that line.
    *   **Stock A**: Rises steadily like a staircase: ₹100 $\rightarrow$ ₹101 $\rightarrow$ ₹102 $\rightarrow$ ₹103. The prices fit the line perfectly, so $R^2 \approx 0.99$.
    *   **Stock B**: Jumps around wildly: ₹100 $\rightarrow$ ₹150 $\rightarrow$ ₹80 $\rightarrow$ ₹120. It ends up higher, but the path was chaotic. The prices deviate far from the line, so $R^2 \approx 0.15$.
5. We calculate the final **Momentum Score** by multiplying the Slope by the $R^2$:
   $$\text{Score} = \text{Annualized Slope} \times R^2$$
   This penalizes Stock B. We prefer the smooth, reliable trend of Stock A.

#### C. Volatility-Based Position Sizing
We don't want to buy the same number of shares for a highly volatile stock as we do for a stable stock. We use the **Average True Range (ATR)** (which is the average daily high-to-low price range) to measure volatility. If a stock is highly volatile, we buy fewer shares. If it is calm, we buy more.

#### D. Exit Rules (Stop-Loss)
To prevent losing all our money if the market suddenly crashes, we implement a **Trailing Stop-Loss**:
*   Suppose we buy a stock at ₹100.
*   We set a trailing stop loss at $8\%$. Initially, if the price drops below ₹92, we sell.
*   If the price rises to ₹150, our stop-loss "trails" it up to ₹138 ($150 - 8\%$).
*   If the price then drops from ₹150 to ₹137, we immediately sell at ₹138, locking in a profit of ₹38 and protecting ourselves from further drops.

#### E. Order Management System (OMS) & Kite API
The OMS is the manager. Every 10 days, it checks the stock rankings. If Stock X is no longer in the top 3, the OMS sends a `SELL` order to the Zerodha Kite API (mocked in our code) to get rid of it. It then spends that cash to `BUY` the new top-ranked stock.

---

## Project 2: ML Enhanced Options Pricing Engine
**Target File**: [`options_pricing_xgb.py`](file:///Users/suryaprasad/Downloads/Intern%20Season/Personal%20Projects/options_pricing_xgb.py)

### 1. What is this project?
This project is an option pricing and risk management platform. It uses the famous **Black-Scholes mathematical formula** to calculate what an option *should* be priced at, uses machine learning (XGBoost/Gradient Boosting) to predict market pricing errors based on stock features, and implements an automated strategy to hedge (protect) the risk of selling options.

```mermaid
graph TD
    A[Underlying Stock & Market Data] --> B[Calculate Technical Features: Returns, Volatility, ATR]
    B --> C[Option Chain Snapshot: Spot, Strike, Expiry]
    C --> D[Black-Scholes Model: Pricing & Greeks]
    D --> E[Solve for Implied Volatility via Newton-Raphson]
    E --> F[Train ML model to forecast future Volatility]
    F --> G[Calculate ML-Adjusted Delta]
    G --> H[Delta Hedging Simulator: Rebalance Stock Positions daily]
```

### 2. Core Concepts Explained Simply

#### A. The Black-Scholes Formula
In 1973, three professors came up with a formula to calculate the "fair price" of an option. It takes 5 inputs:
1.  **Spot Price ($S$)**: The stock's current price.
2.  **Strike Price ($K$)**: The price you are allowed to buy/sell the stock at.
3.  **Time to Expiry ($T$)**: How many days left before the option contract dies.
4.  **Risk-free Interest Rate ($r$)**: What you could earn safely in bank bonds (e.g., 6%).
5.  **Volatility ($\sigma$)**: How much the stock swings. *This is the only input that is not directly observable in the market and must be estimated.*

#### B. Implied Volatility (IV) and the Newton-Raphson Guessing Game
Since we know the actual price at which the option is trading in the stock market, we can work the Black-Scholes formula backward to find out what volatility the market is expecting. This is called **Implied Volatility (IV)**.
*   *How we solve it*: The formula is too complicated to solve backward using algebra. Instead, we use the **Newton-Raphson method** (an intelligent mathematical guessing game):
    1. Make an initial guess for volatility (e.g., 20%).
    2. Plug it into the formula and calculate the price.
    3. See how far our calculated price is from the actual market price.
    4. Adjust our guess using **Vega** (which is a metric that tells us how much the price changes for a small change in volatility).
    5. Repeat until our guess is 99.99% accurate.

#### C. The Greeks (Risk Metrics)
The "Greeks" are parameters that tell us how sensitive the option price is to changes in the market:
*   **Delta ($\Delta$)**: The sensitivity to the stock price. If Delta is $0.60$, it means if the stock price rises by ₹1, the option price will rise by ₹0.60.
*   **Gamma ($\Gamma$)**: The acceleration of Delta. It tells us how fast Delta changes when the stock price moves.
*   **Vega**: The sensitivity to Volatility. If Vega is $0.05$, it means if volatility jumps by $1\%$, the option price rises by ₹0.05.
*   **Theta ($\Theta$)**: Time decay. As an option gets closer to its expiration date, it loses value daily (like an ice cube melting). Theta tells us how much value is lost per day.

#### D. The Machine Learning Enhancement
The traditional Black-Scholes formula assumes that volatility is constant. In reality, volatility changes constantly based on market trends, volume spikes, and recent drops.
*   We use a Machine Learning model (**Gradient Boosting**) to predict the future/implied volatility.
*   *Features used*: We feed the model historical stock returns (5-day, 10-day), Average True Range (ATR), Volume Shocks (is volume higher than usual?), and recent Drawdown.
*   *Walk-Forward Validation*: We evaluate the model using time-series splits. We train on days 0 to 80, and predict days 81 to 95. Then we slide the window forward and train on days 0 to 95, predicting days 96 to 110. This mimics real-world trading and ensures we never train our model on future data.

#### E. Delta Hedging (The Scale Analogy)
Imagine you run a brokerage and you sell a Call Option to a customer. If the stock price rises, the option becomes valuable, and you will owe the customer money. You want to eliminate this risk. You do this by **Delta Hedging**:
*   *Analogy*: Think of a balanced balance scale. One side is the option you sold (negative exposure), the other side is the stock you buy to balance it.
*   If you sell a Call option with a Delta of $0.60$, your net Delta is $-60$ (since you sold it, representing 100 shares). To balance this scale, you buy $60$ shares of the stock (positive Delta). Your total position Delta is now $0$. You are "Delta Neutral".
*   If the stock price rises next day, the option Delta increases to $0.70$. Your scale is tilted. To re-balance, you must buy $10$ more shares of stock (total 70 shares).
*   If the stock price drops, the Delta decreases to $0.50$. You sell $20$ shares of stock.
*   By constantly rebalancing your stock position daily, when the option expires, the gains/losses on your stock position will exactly offset what you have to pay the option holder, leaving you with zero net market risk!
*   **The ML edge**: If you use naive historical volatility to calculate Delta, your hedges will be inaccurate. By using ML-predicted volatility, your Delta is much more accurate, resulting in a cleaner hedge, less risk, and lower transaction cost losses.

---

## Part 3: Interview Q&A Cheatsheet (For Beginners)

Here are the most common questions an interviewer will ask about these projects, written in simple, conversational language:

### Project 1: Quantitative Trading System
**Q: Why do you multiply the regression slope by $R^2$ for momentum?**
> *"If we only look at the slope (how fast the price grew), we might select a stock that jumped 50% in a single day due to a random news event and went sideways the rest of the time. By multiplying the annualized slope by the $R^2$ coefficient, we penalize stocks with erratic price jumps and favor stocks that show a smooth, consistent upward trend."*

**Q: What is the purpose of trailing stop losses?**
> *"A trailing stop-loss protects capital. If we enter a stock at ₹100, we start with a sell limit at ₹92. If the stock goes up to ₹150, our sell limit automatically moves up to ₹138. If the stock crashes, we exit at ₹138, locking in most of our gains and preventing a massive loss."*

**Q: How does the Order Management System rebalance?**
> *"It calculates the target allocation of each stock based on equal weighting. If a stock is no longer in the top 3 ranks, the OMS generates a SELL order for its entire position. It executes all SELL orders first to convert holdings into cash, and then uses that cash to execute BUY orders for the new top-ranked stocks, ensuring we never run out of cash during execution."*

---

### Project 2: Options Pricing & ML Engine
**Q: What is the Newton-Raphson method and why do we need it for Implied Volatility?**
> *"The Black-Scholes formula calculates option prices based on volatility. However, we cannot mathematically rearrange the equation to solve for volatility directly using algebra. Instead, we use the Newton-Raphson method, which is an iterative guessing process. It makes a guess, calculates the price error, adjusts the guess using Vega (the derivative of price with respect to volatility), and repeats this until it finds the exact implied volatility."*

**Q: Why use Machine Learning (XGBoost/Gradient Boosting) instead of standard formulas?**
> *"Traditional Black-Scholes assumes volatility remains constant over time. In the real world, volatility is dynamic and clusters based on stock momentum, volume spikes, and market drawdowns. We train a Gradient Boosting model on these stock features to forecast the future implied volatility, which gives us much more accurate option prices."*

**Q: How does Delta Hedging work in simple terms?**
> *"If we sell a Call option, we have risk if the stock price rises. Delta tells us exactly how many shares we need to buy to cancel out this risk. If the option has a Delta of 0.60, we buy 60 shares of stock. Because the stock price changes daily, Delta also changes, requiring us to buy or sell stock daily to maintain our risk-free, balanced position."*
