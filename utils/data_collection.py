import requests
import pandas as pd
import time
from streamlit import cache_data

COINGECKO_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_COIN = "https://api.coingecko.com/api/v3/coins/{}"
COINGECKO_HISTORY = "https://api.coingecko.com/api/v3/coins/{}/market_chart"

@cache_data(ttl=60*30)  # cache for 30 minutes
def fetch_top_coins(limit=100, vs_currency='usd'):
    params = {
        'vs_currency': vs_currency,
        'order': 'market_cap_desc',
        'per_page': limit,
        'page': 1,
        'sparkline': False
    }
    try:
        resp = requests.get(COINGECKO_MARKETS, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print("Fetch top coins error:", e)
        return []

def fetch_coin_details_df(coins_json, max_retries=2, pause=1.2):
    """Given the markets list, fetch one-by-one coin detail minimal fields and create DataFrame."""
    rows = []
    for coin in coins_json:
        # skip BTC / USDT details if desired
        try:
            url = COINGECKO_COIN.format(coin['id'])
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200:
                j = resp.json()
                market = j.get('market_data', {})
                rows.append({
                    'id': coin['id'],
                    'symbol': coin['symbol'].upper(),
                    'name': coin['name'],
                    'current_price': coin.get('current_price'),
                    'market_cap': coin.get('market_cap'),
                    'total_volume': coin.get('total_volume'),
                    'price_change_percentage_24h': coin.get('price_change_percentage_24h'),
                    'price_change_percentage_7d_in_currency': coin.get('price_change_percentage_7d_in_currency'),
                    'circulating_supply': market.get('circulating_supply'),
                    'max_supply': market.get('max_supply'),
                    'ath': market.get('ath', {}).get('usd'),
                    'atl': market.get('atl', {}).get('usd')
                })
            else:
                # fallback to summary fields
                rows.append({
                    'id': coin['id'],
                    'symbol': coin['symbol'].upper(),
                    'name': coin['name'],
                    'current_price': coin.get('current_price'),
                    'market_cap': coin.get('market_cap'),
                    'total_volume': coin.get('total_volume'),
                    'price_change_percentage_24h': coin.get('price_change_percentage_24h'),
                    'price_change_percentage_7d_in_currency': coin.get('price_change_percentage_7d_in_currency'),
                    'circulating_supply': None,
                    'max_supply': None,
                    'ath': None,
                    'atl': None
                })
        except Exception as e:
            print("coin detail error", coin.get('id'), e)
        time.sleep(pause)
    return pd.DataFrame(rows)

def fetch_historical_df(coin_id, days=90, vs_currency='usd', max_retries=2):
    for attempt in range(max_retries):
        try:
            resp = requests.get(COINGECKO_HISTORY.format(coin_id), params={'vs_currency': vs_currency, 'days': days}, timeout=12)
            resp.raise_for_status()
            data = resp.json()
            prices = data.get('prices', [])
            df = pd.DataFrame(prices, columns=['timestamp', 'price'])
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            print("hist fetch error", coin_id, e)
    return None
