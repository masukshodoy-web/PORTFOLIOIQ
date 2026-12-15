
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px

from portfolio import get_latest_price


# Download historical adjusted prices
@st.cache_data(ttl=900)
def get_risk_history(ticker, period):

    data = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=True
    )

    if data.empty:
        raise ValueError(f"No historical data for {ticker}")

    prices = data["Close"].dropna()
    prices = prices[prices > 0]

    prices.index = (
        pd.to_datetime(prices.index)
        .tz_localize(None)
        .normalize()
    )

    return prices.rename(ticker)


# Main risk analytics page
def render_risk():

    st.title("Portfolio Risk Analytics")

    st.caption(
        "Quantitative risk measurement and "
        "historical performance simulation."
    )

    holdings = st.session_state.get("portfolio", [])

    if not holdings:
        st.info(
            "Add investments in My Portfolio "
            "before analyzing risk."
        )
        return

    # Analysis settings
    col1, col2 = st.columns(2)

    period = col1.selectbox(
        "Historical Period",
        ["6mo", "1y", "2y", "5y"],
        index=1
    )

    risk_free_rate = col2.number_input(
        "Annual Risk-Free Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=4.0,
        step=0.25
    ) / 100

    st.caption(
        "The risk-free rate is an editable assumption."
    )

    # Combine duplicate stock holdings
    quantities = {}

    for asset in holdings:

        ticker = asset["Ticker"]

        quantities[ticker] = (
            quantities.get(ticker, 0)
            + asset["Shares"]
        )

    tickers = list(quantities.keys())

    try:

        with st.spinner("Calculating portfolio risk..."):

            market_values = {
                ticker: quantities[ticker]
                * get_latest_price(ticker)
                for ticker in tickers
            }

            market_values = pd.Series(
                market_values,
                dtype=float
            )

            portfolio_value = market_values.sum()

            weights = market_values / portfolio_value

            symbols = list(
                dict.fromkeys(tickers + ["SPY"])
            )

            historical_prices = [
                get_risk_history(ticker, period)
                for ticker in symbols
            ]

            prices = pd.concat(
                historical_prices,
                axis=1,
                join="inner"
            ).dropna().sort_index()

    except Exception as error:

        st.error(f"Unable to calculate risk: {error}")
        return

    # Historical daily returns
    returns = prices.pct_change().dropna()

    if len(returns) < 60:

        st.warning(
            "Insufficient historical data. "
            "Select a longer analysis period."
        )
        return

    portfolio_returns = (
        returns[tickers] * weights
    ).sum(axis=1)

    benchmark_returns = returns["SPY"]

    # Annualized volatility
    daily_volatility = portfolio_returns.std()

    annual_volatility = (
        daily_volatility * np.sqrt(252)
    )

    # Annualized Sharpe ratio
    daily_risk_free = (
        (1 + risk_free_rate) ** (1 / 252) - 1
    )

    if daily_volatility > 0:

        sharpe_ratio = (
            (portfolio_returns.mean() - daily_risk_free)
            / daily_volatility
        ) * np.sqrt(252)

    else:

        sharpe_ratio = np.nan

    # Simulated portfolio and benchmark performance
    growth = pd.DataFrame({
        "Portfolio": (
            1 + portfolio_returns
        ).cumprod(),

        "S&P 500 ETF": (
            1 + benchmark_returns
        ).cumprod()
    })

    starting_value = pd.DataFrame(
        {
            "Portfolio": [1.0],
            "S&P 500 ETF": [1.0]
        },
        index=[prices.index[0]]
    )

    growth = pd.concat([starting_value, growth])

    portfolio_growth = growth["Portfolio"]

    # Maximum drawdown
    running_peak = portfolio_growth.cummax()

    drawdown = (
        portfolio_growth / running_peak - 1
    )

    max_drawdown = drawdown.min()

    # Historical 95% Value at Risk
    var_95 = max(
        0.0,
        -portfolio_returns.quantile(0.05)
    )

    var_dollars = portfolio_value * var_95

    # Historical simulated return
    total_return = (
        portfolio_growth.iloc[-1] - 1
    )

    benchmark_return = (
        growth["S&P 500 ETF"].iloc[-1] - 1
    )

    # Risk metrics
    st.divider()

    st.subheader("Key Risk Metrics")

    c1, c2 = st.columns(2)

    c1.metric(
        "Annualized Volatility",
        f"{annual_volatility:.2%}"
    )

    c2.metric(
        "Sharpe Ratio",
        f"{sharpe_ratio:.2f}"
        if np.isfinite(sharpe_ratio)
        else "N/A"
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Maximum Drawdown",
        f"{max_drawdown:.2%}"
    )

    c4.metric(
        "Daily Value at Risk (95%)",
        f"${var_dollars:,.2f}"
    )

    st.caption(
        f"Based on {len(returns)} historical return "
        f"observations and 252 trading days per year."
    )

    st.info(
        f"Historical 95% one-day VaR is {var_95:.2%} "
        "of the current portfolio value. "
        "Actual losses may exceed this estimate."
    )

    # Benchmark comparison
    st.divider()

    st.subheader("Portfolio vs. S&P 500")

    c5, c6 = st.columns(2)

    c5.metric(
        "Simulated Portfolio Return",
        f"{total_return:+.2%}"
    )

    c6.metric(
        "Benchmark Return",
        f"{benchmark_return:+.2%}"
    )

    performance = growth * 100

    fig = px.line(
        performance,
        labels={
            "value": "Growth of $100",
            "index": "Date",
            "variable": "Investment"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(fig)

    # Drawdown chart
    st.subheader("Historical Drawdown")

    drawdown_chart = px.area(
        x=drawdown.index,
        y=drawdown * 100,
        labels={
            "x": "Date",
            "y": "Drawdown (%)"
        }
    )

    drawdown_chart.update_traces(
        line_color="#EF553B"
    )

    drawdown_chart.update_layout(
        template="plotly_dark",
        height=350
    )

    st.plotly_chart(drawdown_chart)

    # Correlation matrix
    st.divider()

    st.subheader("Asset Correlation Matrix")

    if len(tickers) >= 2:

        correlation = returns[tickers].corr()

        heatmap = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        heatmap.update_layout(
            template="plotly_dark",
            height=450
        )

        st.plotly_chart(heatmap)

    else:

        st.info(
            "Add at least two different stocks "
            "to compare correlations."
        )

    # Individual asset risk
    st.subheader("Individual Asset Risk")

    asset_risk = pd.DataFrame({
        "Ticker": tickers,
        "Portfolio Weight (%)":
            weights[tickers].values * 100,
        "Annualized Volatility (%)":
            returns[tickers].std().values
            * np.sqrt(252) * 100
    })

    st.dataframe(
        asset_risk.round(2),
        hide_index=True
    )

    # Download risk report
    st.divider()

    st.subheader("Export Risk Report")

    report = pd.DataFrame({
        "Metric": [
            "Portfolio Value (USD)",
            "Annualized Volatility (%)",
            "Sharpe Ratio",
            "Maximum Drawdown (%)",
            "Daily VaR 95% (USD)",
            "Simulated Portfolio Return (%)",
            "Benchmark Return (%)"
        ],
        "Value": [
            portfolio_value,
            annual_volatility * 100,
            sharpe_ratio,
            max_drawdown * 100,
            var_dollars,
            total_return * 100,
            benchmark_return * 100
        ]
    })

    st.download_button(
        "Download Risk Report",
        data=report.round(4).to_csv(index=False),
        file_name="portfolioiq_risk_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Historical simulation assumes daily rebalancing "
        "to current portfolio weights. It does not represent "
        "actual account performance and excludes trading "
        "costs and taxes. Historical results do not "
        "guarantee future performance."
    )
