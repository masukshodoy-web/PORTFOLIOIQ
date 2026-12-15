
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
from portfolio import render_portfolio
from dashboard import render_dashboard
from risk import render_risk
from forecast import render_forecast
from ai_assistant import render_ai_assistant

# Application configuration
st.set_page_config(
    page_title="PortfolioIQ",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Retrieve historical stock market data
@st.cache_data(ttl=900)
def get_stock_data(ticker, period):
    stock = yf.Ticker(ticker)
    return stock.history(
        period=period,
        interval="1d",
        auto_adjust=True
    )

# Sidebar navigation
st.sidebar.title("PortfolioIQ")
st.sidebar.caption("AI Investment Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Stock Analysis",
        "My Portfolio",
        "Risk Analysis",
        "AI Forecasting",
        "AI Assistant"
    ]
)

# ==========================
# DASHBOARD
# ==========================

if page == "Dashboard":
    render_dashboard()

    st.title("PortfolioIQ")
    st.subheader("AI Investment Analytics Platform")

    st.write(
        "Analyze investments, monitor portfolio performance "
        "and explore AI-powered financial insights."
    )

    st.divider()
    st.caption("Demonstration data")

    col1, col2, col3 = st.columns(3)

    col1.metric("Portfolio Value", "$25,840")
    col2.metric("Total Return", "8.42%")
    col3.metric("Total Assets", "4")

    st.divider()
    st.header("Portfolio Overview")

    st.info(
        "Visit Stock Analysis to explore "
        "historical stock market data."
    )

# ==========================
# STOCK ANALYSIS
# ==========================

elif page == "Stock Analysis":

    st.title("Stock Market Analysis")
    st.caption("Historical financial data from Yahoo Finance")

    col1, col2 = st.columns(2)

    ticker = col1.text_input(
        "Enter Stock Symbol",
        value="AAPL"
    ).strip().upper()

    period = col2.selectbox(
        "Select Time Period",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=3
    )

    if ticker:

        try:
            with st.spinner("Retrieving market data..."):
                data = get_stock_data(ticker, period)

        except Exception as error:
            st.error(f"Unable to retrieve data: {error}")
            data = pd.DataFrame()

        if data.empty:
            st.warning(
                "No data available. Check the stock "
                "symbol or try again later."
            )

        else:
            data = data.dropna(subset=["Close"])

            if len(data) < 2:
                st.warning("Insufficient price history.")
                st.stop()

            current_price = data["Close"].iloc[-1]
            initial_price = data["Close"].iloc[0]

            period_return = (
                (current_price / initial_price) - 1
            ) * 100

            daily_returns = data["Close"].pct_change().dropna()

            volatility = (
                daily_returns.std() * np.sqrt(252) * 100
            )

            st.divider()
            st.subheader(f"{ticker} — Market Overview")

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Latest Adjusted Close",
                f"{current_price:,.2f}"
            )

            m2.metric(
                "Period Return",
                f"{period_return:.2f}%"
            )

            m3.metric(
                "Annualized Volatility",
                f"{volatility:.2f}%"
                if len(daily_returns) >= 2 else "N/A"
            )

            st.caption(
                "Prices are in the security's quoted currency."
            )

            # Historical price chart
            st.subheader("Historical Price Performance")

            fig = px.line(
                data,
                x=data.index,
                y="Close",
                labels={
                    "Close": "Adjusted Price",
                    "index": "Date"
                }
            )

            fig.update_traces(
                line_color="#00C896"
            )

            fig.update_layout(
                height=450,
                template="plotly_dark"
            )

            st.plotly_chart(fig)

            # Trading volume chart
            st.subheader("Trading Volume")

            volume_chart = px.bar(
                data,
                x=data.index,
                y="Volume"
            )

            volume_chart.update_traces(
                marker_color="#4285F4"
            )

            volume_chart.update_layout(
                height=300,
                template="plotly_dark"
            )

            st.plotly_chart(volume_chart)

            # Historical market data
            st.subheader("Historical Market Data")

            st.dataframe(
                data.sort_index(ascending=False).round(2)
            )

            # Download market data
            st.download_button(
                label="Download Stock Data",
                data=data.to_csv().encode("utf-8"),
                file_name=f"{ticker}_historical_data.csv",
                mime="text/csv"
            )

    else:
        st.info("Enter a stock ticker to begin.")

# ==========================
# PORTFOLIO MANAGEMENT
# ==========================

elif page == "My Portfolio":

    render_portfolio()

# ==========================
# RISK ANALYSIS
# ==========================

elif page == "Risk Analysis":

    render_risk()

# ==========================
# AI ASSISTANT
# ==========================

elif page == "AI Forecasting":

    render_forecast()

elif page == "AI Assistant":

    render_ai_assistant()

# Application footer
st.divider()

st.caption(
    "PortfolioIQ v0.7.0 | "
)
