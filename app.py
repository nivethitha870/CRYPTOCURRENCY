import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta
import time

# utils
from utils.data_collection import fetch_top_coins, fetch_coin_details_df, fetch_historical_df
from utils.preprocessing import process_coin_dataframe, perform_eda, perform_clustering
from utils.ml_models import train_models_for_coin, save_models_if_needed
from utils.portfolio_optimization import optimize_portfolio_df
from utils.backtesting import backtest_top_coins

st.set_page_config(page_title="Crypto Portfolio Optimizer", layout="wide", page_icon="💰")

st.markdown("""<style>
 .main-header { font-size: 2.2rem; color: #1f77b4; text-align: center; margin-bottom: 1rem; }
 .sub-header { font-size: 1.1rem; color: #ff7f0e; margin-top: 1rem; }
</style>""", unsafe_allow_html=True)

# session state
if 'portfolio_data' not in st.session_state:
    st.session_state.portfolio_data = None
if 'ml_results' not in st.session_state:
    st.session_state.ml_results = {}
if 'selected_coins' not in st.session_state:
    st.session_state.selected_coins = pd.DataFrame()

# Sidebar inputs
st.sidebar.title("Configuration")
investment_capital = st.sidebar.number_input("Investment Capital ($)", min_value=100.0, value=10000.0, step=100.0)
num_coins = st.sidebar.slider("Number of Coins to Analyze", 20, 100, 50)
page = st.sidebar.radio("Navigation", ["Data Collection", "EDA & Preprocessing", "ML Analysis", "Portfolio Optimization", "Backtesting"])

btc_allocation = investment_capital * 0.20
usdt_allocation = investment_capital * 0.20
reserve = investment_capital * 0.10
altcoin_budget = investment_capital * 0.50

st.sidebar.markdown("---")
st.sidebar.markdown("### Fund Allocation")
st.sidebar.write(f"**BTC (20%):** ${btc_allocation:,.2f}")
st.sidebar.write(f"**USDT (20%):** ${usdt_allocation:,.2f}")
st.sidebar.write(f"**Reserve (10%):** ${reserve:,.2f}")
st.sidebar.write(f"**Altcoins (50%):** ${altcoin_budget:,.2f}")

# Pages
if page == "Data Collection":
    st.markdown("<h1 class='main-header'>🔍 Data Collection</h1>", unsafe_allow_html=True)
    st.write("Fetch top coins from CoinGecko and process details.")
    if st.button("Fetch & Process Coins"):
        with st.spinner("Fetching top coins..."):
            coins = fetch_top_coins(limit=num_coins)
            if not coins:
                st.error("Failed to fetch coins.")
            else:
                df = fetch_coin_details_df(coins)
                df_processed = process_coin_dataframe(df)
                st.session_state.portfolio_data = df_processed
                st.success(f"Processed {len(df_processed)} coins.")
                st.dataframe(df_processed, use_container_width=True)

    if st.session_state.portfolio_data is not None:
        st.info(f"Loaded {len(st.session_state.portfolio_data)} processed coins")

elif page == "EDA & Preprocessing":
    st.markdown("<h1 class='main-header'>📊 EDA & Preprocessing</h1>", unsafe_allow_html=True)
    if st.session_state.portfolio_data is None:
        st.warning("Fetch and process data first on the 'Data Collection' page.")
    else:
        df = st.session_state.portfolio_data.copy()
        valid_df = perform_eda(df)
        clustered = perform_clustering(valid_df)
        st.session_state.portfolio_data = clustered
        st.success("EDA & Clustering complete!")

elif page == "ML Analysis":
    st.markdown("<h1 class='main-header'>🤖 ML Analysis</h1>", unsafe_allow_html=True)
    if st.session_state.portfolio_data is None:
        st.warning("Complete EDA & Preprocessing first.")
    else:
        valid_df = st.session_state.portfolio_data[st.session_state.portfolio_data['is_valid'] == True].copy()
        num_ml_coins = st.slider("Number of coins for ML analysis", 3, 12, 6)
        top_coins_for_ml = valid_df.nlargest(num_ml_coins, 'market_cap')
        st.info(f"Will train models for {len(top_coins_for_ml)} coins (may take time).")

        if st.button("Run ML Predictions"):
            st.session_state.ml_results = {}
            progress = st.progress(0)
            for i, row in enumerate(top_coins_for_ml.itertuples(), start=1):
                with st.spinner(f"Training for {row.name}..."):
                    res = train_models_for_coin(row.id, row.name)
                    if res is not None:
                        st.session_state.ml_results[row.id] = res
                progress.progress(i / len(top_coins_for_ml))
                # light pause to be API-friendly
                time.sleep(1.0)
            save_models_if_needed()
            st.success("ML training completed.")
            # present summary
            summary = []
            for cid, info in st.session_state.ml_results.items():
                summary.append({
                    'id': cid,
                    'name': info.get('coin_name'),
                    'best_model': info.get('best_model'),
                    'r2': info.get('r2_best', None),
                    'predicted_change(30d%)': info.get('predicted_change_pct', None)
                })
            st.dataframe(pd.DataFrame(summary), use_container_width=True)

elif page == "Portfolio Optimization":
    st.markdown("<h1 class='main-header'>💼 Portfolio Optimization</h1>", unsafe_allow_html=True)
    if not st.session_state.ml_results:
        st.warning("Run ML Analysis first.")
    else:
        valid_df = st.session_state.portfolio_data[st.session_state.portfolio_data['is_valid'] == True].copy()
        optimized = optimize_portfolio_df(valid_df, st.session_state.ml_results, altcoin_budget)
        st.session_state.selected_coins = optimized
        st.markdown("### Recommended Altcoin Allocation")
        st.dataframe(optimized[['symbol', 'name', 'predicted_return', 'r2_score', 'allocation', 'allocation_pct']], use_container_width=True)

        # show final portfolio including BTC/USDT/reserve
        final_portfolio = pd.DataFrame({
            'Asset': ['Bitcoin (BTC)', 'Tether (USDT)', 'Reserve'] + optimized['symbol'].tolist(),
            'Allocation ($)': [btc_allocation, usdt_allocation, reserve] + optimized['allocation'].tolist(),
        })
        st.markdown("### Complete Portfolio Allocation")
        st.dataframe(final_portfolio, use_container_width=True)

elif page == "Backtesting":
    st.markdown("<h1 class='main-header'>📈 Backtesting</h1>", unsafe_allow_html=True)
    if st.session_state.selected_coins is None or st.session_state.selected_coins.empty:
        st.warning("Run Portfolio Optimization first.")
    else:
        with st.spinner("Running backtest..."):
            backtest_top_coins(st.session_state.selected_coins, investment_capital)
        st.success("Backtest complete.")
