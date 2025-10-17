import pandas as pd
import numpy as np
import streamlit as st
from .data_collection import fetch_historical_df
import plotly.express as px

def backtest_top_coins(top_coins_df, investment_capital):
    """
    top_coins_df: DataFrame with columns ['id','symbol','allocation']
    """
    results = []
    for _, row in top_coins_df.iterrows():
        cid = row['id']
        hist = fetch_historical_df(cid, days=90)
        if hist is None or len(hist) < 2:
            continue
        hist = hist.sort_values('date').reset_index(drop=True)
        start = hist['price'].iloc[0]
        end = hist['price'].iloc[-1]
        ret = ((end - start) / start) * 100
        returns_series = hist['price'].pct_change().fillna(0)
        vol = returns_series.std() * np.sqrt(365) * 100
        # drawdown
        rolling_max = hist['price'].cummax()
        drawdown = (hist['price'] - rolling_max) / rolling_max
        max_dd = drawdown.min() * 100
        results.append({
            'id': cid,
            'symbol': row['symbol'],
            'initial_price': start,
            'final_price': end,
            'returns': ret,
            'allocation': row['allocation'],
            'volatility': vol,
            'max_drawdown': max_dd,
            'sharpe': (ret/100) / (vol/100) if vol>0 else 0
        })

    if not results:
        st.warning("No backtest results (failed to fetch histories).")
        return

    df = pd.DataFrame(results)
    df['weighted_returns'] = df['returns'] * (df['allocation'] / df['allocation'].sum())
    ml_strategy_return = df['weighted_returns'].sum()
    equal_return = (df['returns'] * (1 / len(df))).sum()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("ML Strategy 3-month Return", f"{ml_strategy_return:.2f}%")
    with col2:
        st.metric("Equal-weight HODL Return", f"{equal_return:.2f}%")

    st.markdown("### Per-coin backtest")
    st.dataframe(df[['symbol','returns','volatility','max_drawdown','sharpe','allocation']], use_container_width=True)

    # Visuals
    fig = px.bar(df, x='symbol', y='returns', title='3-Month Returns by Coin', labels={'returns':'Returns (%)'})
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(df, x='volatility', y='returns', size='allocation', hover_name='symbol',
                      title='Risk vs Return')
    st.plotly_chart(fig2, use_container_width=True)
