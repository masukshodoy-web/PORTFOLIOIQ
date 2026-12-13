
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.express as px
import math


# Retrieve the latest available closing price
@st.cache_data(ttl=900)
def get_latest_price(ticker):

    stock = yf.Ticker(ticker)

    history = stock.history(
        period="5d",
        auto_adjust=False
    )

    if history.empty:
        raise ValueError("No market data available.")

    currency = stock.get_history_metadata().get("currency")

    if currency != "USD":
        raise ValueError("Only USD assets are supported.")

    prices = history["Close"].dropna()

    if prices.empty:
        raise ValueError("No closing price available.")

    price = float(prices.iloc[-1])

    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid market price.")

    return price


# Portfolio management page
def render_portfolio():

    st.title("Portfolio Management")

    st.caption(
        "Track investments and analyze portfolio performance."
    )

    st.caption("All monetary values are in USD.")

    # Initialize portfolio storage
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = []

    # Add investment form
    st.subheader("Add Investment")

    with st.form("investment_form"):

        col1, col2, col3 = st.columns(3)

        ticker = col1.text_input(
            "Stock Symbol",
            placeholder="AAPL"
        ).strip().upper()

        quantity = col2.number_input(
            "Number of Shares",
            min_value=0.0001,
            value=1.0,
            format="%.4f"
        )

        purchase_price = col3.number_input(
            "Purchase Price per Share",
            min_value=0.01,
            value=100.0,
            step=1.0
        )

        submitted = st.form_submit_button(
            "Add Investment"
        )

    if submitted:

        if not ticker:
            st.error("Please enter a stock symbol.")

        else:
            try:
                get_latest_price(ticker)

                st.session_state.portfolio.append({
                    "Ticker": ticker,
                    "Shares": quantity,
                    "Purchase Price": purchase_price
                })

                st.success(
                    f"{ticker} added successfully!"
                )

            except Exception as error:
                st.error(f"Unable to add stock: {error}")

    # Portfolio holdings
    if not st.session_state.portfolio:

        st.info("Add your first investment to get started.")
        return

    st.divider()

    st.subheader("Your Investments")

    results = []
    unavailable = []

    for asset in st.session_state.portfolio:

        ticker = asset["Ticker"]
        shares = asset["Shares"]
        purchase = asset["Purchase Price"]

        invested = shares * purchase

        try:
            current_price = get_latest_price(ticker)

            market_value = shares * current_price

            profit_loss = market_value - invested

            percentage_return = (
                profit_loss / invested
            ) * 100

        except Exception:

            current_price = float("nan")
            market_value = float("nan")
            profit_loss = float("nan")
            percentage_return = float("nan")

            unavailable.append(ticker)

        results.append({
            "Ticker": ticker,
            "Shares": shares,
            "Purchase Price": purchase,
            "Current Price": current_price,
            "Invested Capital": invested,
            "Market Value": market_value,
            "Profit/Loss": profit_loss,
            "Return (%)": percentage_return
        })

    portfolio = pd.DataFrame(results)

    # Portfolio calculations
    total_invested = portfolio["Invested Capital"].sum()

    st.subheader("Portfolio Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Invested",
        f"${total_invested:,.2f}"
    )

    if unavailable:

        st.warning(
            "Prices unavailable for: "
            + ", ".join(sorted(set(unavailable)))
        )

        c2.metric("Market Value", "N/A")
        c3.metric("Total Profit/Loss", "N/A")
        c4.metric("Total Return", "N/A")

    else:

        total_value = portfolio["Market Value"].sum()

        total_profit = total_value - total_invested

        total_return = (
            total_profit / total_invested
        ) * 100

        c2.metric(
            "Market Value",
            f"${total_value:,.2f}"
        )

        c3.metric(
            "Total Profit/Loss",
            f"${total_profit:,.2f}"
        )

        c4.metric(
            "Total Return",
            f"{total_return:.2f}%"
        )

    # Holdings table
    st.dataframe(
        portfolio.round(2),
        hide_index=True
    )

    # Portfolio charts
    if not unavailable:

        st.divider()

        chart1, chart2 = st.columns(2)

        allocation_data = (
            portfolio.groupby("Ticker", as_index=False)
            ["Market Value"].sum()
        )

        allocation = px.pie(
            allocation_data,
            names="Ticker",
            values="Market Value",
            hole=0.55,
            title="Portfolio Allocation"
        )

        allocation.update_layout(
            template="plotly_dark"
        )

        chart1.plotly_chart(allocation)

        performance_data = (
            portfolio.groupby("Ticker", as_index=False)
            ["Profit/Loss"].sum()
        )

        performance = px.bar(
            performance_data,
            x="Ticker",
            y="Profit/Loss",
            color="Profit/Loss",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="Investment Performance"
        )

        performance.update_layout(
            template="plotly_dark"
        )

        chart2.plotly_chart(performance)

    # Download portfolio
    st.download_button(
        "Download Portfolio CSV",
        data=portfolio.to_csv(index=False).encode("utf-8"),
        file_name="portfolioiq_investments.csv",
        mime="text/csv"
    )

    # Remove individual investment
    st.divider()
    st.subheader("Manage Investments")

    selected = st.selectbox(
        "Select investment to remove",
        options=range(len(st.session_state.portfolio)),
        format_func=lambda i: (
            f"{i + 1}. "
            f"{st.session_state.portfolio[i]['Ticker']}"
        )
    )

    if st.button("Remove Selected Investment"):

        st.session_state.portfolio.pop(selected)
        st.rerun()

    if st.button("Clear Portfolio"):

        st.session_state.portfolio = []
        st.rerun()

    st.caption(
        "Valuations use the latest available daily closing "
        "prices. Returns exclude dividends, fees and taxes."
    )
