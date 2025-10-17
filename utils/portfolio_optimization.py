import pandas as pd
import numpy as np

def optimize_portfolio_df(valid_coins_df, ml_results_dict, altcoin_budget):
    """
    valid_coins_df: DataFrame with coin info (id, symbol, name, market_cap, total_volume)
    ml_results_dict: {coin_id: {predicted_change_pct, r2_best, ...}}
    """
    rows = []
    for cid, res in ml_results_dict.items():
        try:
            coin_row = valid_coins_df[valid_coins_df['id'] == cid].iloc[0]
        except IndexError:
            continue
        predicted_return = res.get('predicted_change_pct', 0)
        r2 = res.get('r2_best', 0)
        market_cap = max(1.0, coin_row.get('market_cap', 1.0))
        total_volume = max(1.0, coin_row.get('total_volume', 1.0))

        market_cap_score = np.log(market_cap + 1) / 10
        volume_score = np.log(total_volume + 1) / 10

        total_score = (predicted_return * 0.4) + (r2 * 10) + (market_cap_score * 0.3) + (volume_score * 0.3)
        rows.append({
            'id': cid,
            'symbol': coin_row['symbol'],
            'name': coin_row['name'],
            'predicted_return': predicted_return,
            'r2_score': r2,
            'market_cap': market_cap,
            'total_volume': total_volume,
            'total_score': total_score,
            'current_price': coin_row['current_price']
        })

    scored = pd.DataFrame(rows).sort_values('total_score', ascending=False)
    if scored.empty:
        return scored

    top = scored.head(10).copy()
    ssum = top['total_score'].sum()
    if ssum == 0:
        top['allocation'] = altcoin_budget / len(top)
    else:
        top['allocation'] = (top['total_score'] / ssum) * altcoin_budget
    top['allocation_pct'] = (top['allocation'] / altcoin_budget) * 100
    return top.reset_index(drop=True)
