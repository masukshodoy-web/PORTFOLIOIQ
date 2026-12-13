
import streamlit as st
import pandas as pd
import plotly.express as px
from portfolio import get_latest_price


def render_dashboard():

    st.title("PortfolioIQ")

    st.caption("Intelligent Investment Analytics Platform")

    st.divider()

    holdings = st.session_state.get("portfolio", [])

    if not holdings:

        st.info(
            "Your portfolio is currently empty. "
            "Go to My Portfolio to add investments."
        )

        return

    records = []
    unavailable = []

    # Calculate portfolio values
    for asset in holdings:

        ticker = asset["Ticker"]
        shares = asset["Shares"]
        purchase_price = asset["Purchase Price"]

        try:

            current_price = get_latest_price(ticker)

        except Exception:

            unavailable.append(ticker)
            continue

        invested = shares * purchase_price
        market_value = shares * current_price
        profit = market_value - invested

        records.append({
            "Ticker": ticker,
            "Shares": shares,
            "Invested": invested,
            "Market Value": market_value,
            "Profit/Loss": profit
        })

    if unavailable:

        st.warning(
            "Market data unavailable for: "
            + ", ".join(sorted(set(unavailable)))
        )

        st.info(
            "Dashboard totals are temporarily unavailable "
            "to avoid displaying incomplete valuations."
        )

        return

    df = pd.DataFrame(records)

    # Combine holdings of the same stock
    summary = df.groupby(
        "Ticker", as_index=False
    ).sum(numeric_only=True)

    summary["Return (%)"] = (
        summary["Profit/Loss"]
        / summary["Invested"] * 100
    )

    total_invested = summary["Invested"].sum()

    total_value = summary["Market Value"].sum()

    total_profit = total_value - total_invested

    total_return = total_profit / total_invested * 100

    total_assets = len(summary)

    summary["Weight (%)"] = (
        summary["Market Value"]
        / total_value * 100
    )

    # Dashboard metrics
    st.subheader("Portfolio Overview")

    c1, c2 = st.columns(2)

    c1.metric(
        "Portfolio Market Value",
        f"${total_value:,.2f}",
        f"{total_return:+.2f}% vs. cost"
    )

    c2.metric(
        "Total Invested Capital",
        f"${total_invested:,.2f}"
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Unrealized Profit / Loss",
        f"${total_profit:,.2f}"
    )

    c4.metric(
        "Total Unique Assets",
        total_assets
    )

    st.caption(
        "All amounts in USD. "
        "Based on latest available daily closing prices."
    )

    st.divider()

    # Portfolio allocation
    st.subheader("Asset Allocation")

    allocation = px.pie(
        summary,
        names="Ticker",
        values="Market Value",
        hole=0.60
    )

    allocation.update_layout(
        template="plotly_dark",
        height=400
    )

    allocation.update_traces(
        textinfo="label+percent"
    )

    st.plotly_chart(allocation)

    # Investment performance
    st.subheader("Investment Performance")

    performance = px.bar(
        summary.sort_values(
            "Profit/Loss",
            ascending=True
        ),
        x="Profit/Loss",
        y="Ticker",
        orientation="h",
        color="Profit/Loss",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0
    )

    performance.update_layout(
        template="plotly_dark",
        height=350,
        coloraxis_showscale=False
    )

    st.plotly_chart(performance)

    st.divider()

    # Portfolio insights
    st.subheader("Portfolio Insights")

    best = summary.loc[
        summary["Return (%)"].idxmax()
    ]

    worst = summary.loc[
        summary["Return (%)"].idxmin()
    ]

    largest = summary.loc[
        summary["Weight (%)"].idxmax()
    ]

    c5, c6 = st.columns(2)

    c5.metric(
        "Highest Return",
        best["Ticker"],
        f'{best["Return (%)"]:+.2f}%'
    )

    c6.metric(
        "Lowest Return",
        worst["Ticker"],
        f'{worst["Return (%)"]:+.2f}%'
    )

    st.subheader("Concentration Indicator")

    largest_weight = largest["Weight (%)"]

    st.write(
        f'{largest["Ticker"]} represents '
        f'{largest_weight:.2f}% of your portfolio.'
    )

    st.progress(
        float(largest_weight / 100)
    )

    if largest_weight >= 50:

        st.warning(
            "High concentration: one asset represents "
            "at least half of the portfolio."
        )

    elif largest_weight >= 25:

        st.info(
            "Moderate single-asset concentration."
        )

    else:

        st.success(
            "Lower single-asset concentration."
        )

    st.caption(
        "This is a simple concentration indicator, "
        "not a comprehensive financial risk assessment."
    )

    st.divider()

    # Holdings summary
    st.subheader("Holdings Summary")

    st.dataframe(
        summary.round(2),
        hide_index=True
    )

    st.download_button(
        "Download Portfolio Summary",
        data=summary.to_csv(index=False),
        file_name="portfolio_summary.csv",
        mime="text/csv"
    )
