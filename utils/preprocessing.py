import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans

def check_supply_ratio_row(row):
    circ = row.get('circulating_supply') or 0
    maxs = row.get('max_supply') or 0
    if maxs == 0 or pd.isna(maxs):
        return True, 100.0
    ratio = (circ / maxs) * 100 if maxs else 0
    return ratio >= 50, ratio

def process_coin_dataframe(df):
    """Take cleaned df from data_collection and append is_valid and supply_ratio"""
    df = df.copy()
    df['circulating_supply'] = df['circulating_supply'].astype('float64')
    df['max_supply'] = df['max_supply'].astype('float64')
    valid_flags = df.apply(lambda r: check_supply_ratio_row(r), axis=1)
    df['is_valid'] = [v[0] for v in valid_flags]
    df['supply_ratio'] = [v[1] for v in valid_flags]
    # drop coins with extremely low price or no market cap
    df = df[df['market_cap'].notnull()]
    df = df[df['current_price'].notnull()]
    df.reset_index(drop=True, inplace=True)
    return df

def perform_eda(df):
    st.markdown("### Exploratory Data Analysis")
    valid_df = df[df['is_valid'] == True].copy()
    col1, col2 = st.columns(2)
    with col1:
        st.write("Top 10 by market cap")
        st.dataframe(valid_df.nlargest(10, 'market_cap')[['symbol', 'name', 'current_price', 'market_cap']], use_container_width=True)
    with col2:
        fig = px.histogram(valid_df, x='current_price', nbins=30, title='Price Distribution')
        st.plotly_chart(fig, use_container_width=True)
    return valid_df

def perform_clustering(df, features=None, n_clusters=4):
    df = df.copy()
    if features is None:
        features = ['current_price', 'market_cap', 'total_volume', 'price_change_percentage_24h', 'price_change_percentage_7d_in_currency', 'supply_ratio']
    df[features] = df[features].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X)
    st.write("Cluster counts:")
    st.write(df['cluster'].value_counts())
    return df
