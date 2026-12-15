
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score


# Download historical market data
@st.cache_data(ttl=900)
def get_forecast_data(ticker, period):

    data = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=True
    )

    if data.empty:
        raise ValueError("No historical data available.")

    return data.sort_index()


# Feature engineering
def prepare_features(data):

    df = data[["Close"]].copy()
    df = df[df["Close"] > 0]

    df["Return_1D"] = df["Close"].pct_change()

    df["Return_5D"] = df["Close"].pct_change(5)

    df["MA_5"] = (
        df["Close"] / df["Close"].rolling(5).mean() - 1
    )

    df["MA_20"] = (
        df["Close"] / df["Close"].rolling(20).mean() - 1
    )

    df["Volatility"] = (
        df["Return_1D"].rolling(20).std()
    )

    df["Momentum"] = df["Close"].pct_change(10)

    df["Target"] = (
        df["Close"].shift(-1) / df["Close"] - 1
    )

    df["Next_Close"] = df["Close"].shift(-1)

    df["Target_Date"] = (
        pd.Series(df.index, index=df.index).shift(-1)
    )

    return df.replace([np.inf, -np.inf], np.nan)


# Machine learning page
def render_forecast():

    st.title("AI Stock Forecasting")

    st.caption(
        "Experimental machine learning models "
        "for financial market prediction."
    )

    col1, col2 = st.columns(2)

    ticker = col1.text_input(
        "Stock Symbol",
        value="AAPL"
    ).strip().upper()

    period = col2.selectbox(
        "Training Data Period",
        ["1y", "2y", "5y"],
        index=1
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            random_state=42
        )
    }

    model_name = st.selectbox(
        "Forecasting Model",
        list(models.keys())
    )

    if not ticker:
        st.info("Enter a stock symbol.")
        return

    try:

        with st.spinner("Preparing market data..."):

            data = get_forecast_data(ticker, period)

            df = prepare_features(data)

    except Exception as error:

        st.error(f"Unable to retrieve data: {error}")
        return

    features = [
        "Return_1D",
        "Return_5D",
        "MA_5",
        "MA_20",
        "Volatility",
        "Momentum"
    ]

    # Keep the latest features for future prediction
    available = df.dropna(subset=features)

    training_data = available.dropna(
        subset=["Target", "Next_Close", "Target_Date"]
    )

    if len(training_data) < 100:

        st.warning(
            "Insufficient data. Select a longer period."
        )
        return

    # Chronological 80/20 train-test split
    split = int(len(training_data) * 0.8)

    train = training_data.iloc[:split]
    test = training_data.iloc[split:]

    X_train = train[features]
    y_train = train["Target"]

    X_test = test[features]

    actual_prices = test["Next_Close"].to_numpy()
    current_prices = test["Close"].to_numpy()

    results = []
    predictions = {}

    # Naive baseline: tomorrow equals today
    baseline = current_prices.copy()

    results.append({
        "Model": "Naive Baseline",
        "RMSE": np.sqrt(
            mean_squared_error(actual_prices, baseline)
        ),
        "MAE": mean_absolute_error(
            actual_prices, baseline
        ),
        "R2": r2_score(actual_prices, baseline)
    })

    # Train and evaluate all three models
    with st.spinner("Training machine learning models..."):

        for name, model in models.items():

            model.fit(X_train, y_train)

            predicted_returns = model.predict(X_test)

            predicted_prices = (
                current_prices * (1 + predicted_returns)
            )

            predictions[name] = predicted_prices

            results.append({
                "Model": name,
                "RMSE": np.sqrt(
                    mean_squared_error(
                        actual_prices, predicted_prices
                    )
                ),
                "MAE": mean_absolute_error(
                    actual_prices, predicted_prices
                ),
                "R2": r2_score(
                    actual_prices, predicted_prices
                )
            })

    results_df = pd.DataFrame(results)

    # Model evaluation
    st.divider()
    st.subheader("Model Performance")

    selected = results_df.loc[
        results_df["Model"] == model_name
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("RMSE", f'{selected["RMSE"]:.4f}')

    c2.metric("MAE", f'{selected["MAE"]:.4f}')

    c3.metric("R² Score", f'{selected["R2"]:.4f}')

    st.caption(
        f"Training observations: {len(train)} | "
        f"Testing observations: {len(test)}"
    )

    # Actual vs predicted prices
    st.subheader("Actual vs. Predicted Prices")

    comparison = pd.DataFrame({
        "Date": test["Target_Date"].to_numpy(),
        "Actual Price": actual_prices,
        "Predicted Price": predictions[model_name],
        "Naive Baseline": baseline
    }).set_index("Date")

    fig = px.line(
        comparison,
        labels={
            "value": "Adjusted Price",
            "variable": "Series"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(fig)

    # Compare models
    st.subheader("Machine Learning Model Comparison")

    st.dataframe(
        results_df.sort_values("RMSE").round(4),
        hide_index=True
    )

    chart = px.bar(
        results_df,
        x="Model",
        y="RMSE",
        color="Model",
        title="Model Error Comparison"
    )

    chart.update_layout(
        template="plotly_dark",
        height=350,
        showlegend=False
    )

    st.plotly_chart(chart)

    # Refit selected model using all known targets
    final_model = models[model_name]

    final_model.fit(
        training_data[features],
        training_data["Target"]
    )

    latest = available.iloc[[-1]]

    predicted_return = float(
        final_model.predict(latest[features])[0]
    )

    latest_price = float(
        latest["Close"].iloc[0]
    )

    forecast_price = (
        latest_price * (1 + predicted_return)
    )

    st.divider()
    st.subheader("Next Trading Day Forecast")

    a, b, c = st.columns(3)

    a.metric(
        "Latest Adjusted Close",
        f"{latest_price:,.2f}"
    )

    b.metric(
        "Predicted Price",
        f"{forecast_price:,.2f}"
    )

    c.metric(
        "Predicted Change",
        f"{predicted_return:+.2%}"
    )

    st.caption(
        f"Selected model: {model_name}. "
        "Prices are in the security's quoted currency."
    )

    st.warning(
        "This is an experimental machine learning "
        "forecast, not a guaranteed future price "
        "or investment recommendation."
    )

    # Export model evaluation
    st.download_button(
        "Download ML Evaluation Report",
        data=results_df.to_csv(index=False),
        file_name=f"{ticker}_ml_report.csv",
        mime="text/csv"
    )
