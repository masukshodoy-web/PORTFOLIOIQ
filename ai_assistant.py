
import os
import streamlit as st
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from portfolio import get_latest_price


# Load API configuration
load_dotenv(Path(__file__).with_name(".env"))


# Prepare financial portfolio data
def get_portfolio_context():

    holdings = st.session_state.get("portfolio", [])

    if not holdings:
        return None

    records = []

    for asset in holdings:

        ticker = asset["Ticker"]
        shares = asset["Shares"]
        purchase_price = asset["Purchase Price"]

        current_price = get_latest_price(ticker)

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

    df = pd.DataFrame(records)

    df = df.groupby(
        "Ticker", as_index=False
    ).sum(numeric_only=True)

    total_invested = df["Invested"].sum()

    total_value = df["Market Value"].sum()

    total_profit = total_value - total_invested

    total_return = (
        total_profit / total_invested * 100
    )

    df["Return (%)"] = (
        df["Profit/Loss"] / df["Invested"] * 100
    )

    df["Weight (%)"] = (
        df["Market Value"] / total_value * 100
    )

    context = {
        "Currency": "USD",
        "Total Invested": round(float(total_invested), 2),
        "Market Value": round(float(total_value), 2),
        "Total Profit": round(float(total_profit), 2),
        "Total Return (%)": round(float(total_return), 2),
        "Total Assets": len(df),
        "Holdings": df.round(2).to_dict(
            orient="records"
        )
    }

    return context


# Generate analysis using OpenAI
def generate_ai_analysis(context):

    api_key = os.getenv("OPENAI_API_KEY")

    model = os.getenv(
        "OPENAI_MODEL",
        "gpt-6.1-terra"
    )

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing from .env"
        )

    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=0
    )

    instructions = """
    You are PortfolioIQ, an educational financial
    analytics assistant.

    Analyze the supplied portfolio data accurately.

    Follow these rules:

    1. Use only the financial figures provided.
    2. Never invent stock prices or financial metrics.
    3. Explain concepts in clear professional English.
    4. Distinguish observations from assumptions.
    5. Do not guarantee future returns.
    6. Do not provide personalized buy or sell advice.
    7. Explain when information is insufficient.

    Structure your analysis into:

    ## Executive Summary
    ## Portfolio Performance
    ## Asset Allocation and Diversification
    ## Risk Considerations
    ## Key Observations
    ## Further Research

    Keep the report concise and informative.
    """

    prompt = f"""
    Analyze the following investment portfolio:

    {context}

    All monetary values are in USD.

    Market values use the latest available daily
    closing prices. Returns exclude dividends,
    transaction fees and taxes.

    Do not invent volatility, Sharpe ratio,
    correlations or maximum drawdown because
    those statistics are not provided here.
    """

    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=prompt,
        reasoning={"effort": "none"},
        max_output_tokens=1800,
        store=False
    )

    result = response.output_text

    if not result:
        raise RuntimeError(
            "The model returned no analysis."
        )

    return result


# AI assistant interface
def render_ai_assistant():

    st.title("AI Investment Assistant")

    st.caption(
        "Generative AI-powered portfolio analysis "
        "and financial insights."
    )

    # API configuration
    api_key = os.getenv("OPENAI_API_KEY")

    model = os.getenv(
        "OPENAI_MODEL",
        "gpt-6.1-terra"
    )

    if not api_key:

        st.warning(
            "OpenAI API key is not configured."
        )

        st.info(
            "Add your API key to the .env file "
            "and restart PortfolioIQ."
        )

        return

    st.caption(f"AI Model: {model}")

    # Retrieve portfolio
    try:

        with st.spinner("Preparing portfolio data..."):

            context = get_portfolio_context()

    except Exception:

        st.error(
            "Unable to retrieve portfolio market data."
        )
        return

    if context is None:

        st.info(
            "Add investments in My Portfolio "
            "before generating AI analysis."
        )

        return

    # Financial summary
    st.subheader("Portfolio Summary")

    c1, c2 = st.columns(2)

    c1.metric(
        "Portfolio Value",
        f'${context["Market Value"]:,.2f}'
    )

    c2.metric(
        "Total Return",
        f'{context["Total Return (%)"]:+.2f}%'
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Unrealized Profit / Loss",
        f'${context["Total Profit"]:,.2f}'
    )

    c4.metric(
        "Total Assets",
        context["Total Assets"]
    )

    st.divider()

    # Data sent to the AI model
    with st.expander("View Portfolio Data"):

        st.dataframe(
            pd.DataFrame(context["Holdings"]),
            hide_index=True
        )

    st.subheader("Generate AI Analysis")

    st.caption(
        "The portfolio figures will be sent to "
        "the OpenAI API. API charges may apply."
    )

    consent = st.checkbox(
        "I agree to send these portfolio figures "
        "to the AI service."
    )

    if st.button(
        "Generate AI Portfolio Analysis",
        type="primary",
        disabled=not consent
    ):

        try:

            with st.spinner(
                "AI is analyzing your portfolio..."
            ):

                analysis = generate_ai_analysis(
                    context
                )

                st.session_state["ai_analysis"] = {
                    "context": context,
                    "model": model,
                    "report": analysis
                }

        except Exception as error:

            status = getattr(
                error, "status_code", None
            )

            if status == 401:
                st.error(
                    "Invalid API key. Check .env."
                )

            elif status == 429:
                st.error(
                    "API quota or rate limit reached. "
                    "Check your API billing and usage."
                )

            elif status in (403, 404):
                st.error(
                    "Model access unavailable. "
                    "Check your API model configuration."
                )

            else:
                st.error(
                    "AI request failed. Error type: "
                    + type(error).__name__
                )

    # Display the generated analysis
    saved = st.session_state.get("ai_analysis")

    if (
        saved
        and saved["context"] == context
        and saved["model"] == model
    ):

        st.divider()

        st.header("AI Portfolio Insights")

        st.markdown(saved["report"])

        st.download_button(
            "Download AI Analysis",
            data=saved["report"],
            file_name="portfolioiq_ai_analysis.md",
            mime="text/markdown"
        )

        if st.button("Clear Analysis"):

            st.session_state.pop(
                "ai_analysis", None
            )

            st.rerun()

    st.divider()

    st.caption(
        "AI-generated analysis may contain errors. "
        "For educational and research purposes only."
    )
