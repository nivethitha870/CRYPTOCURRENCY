# 💹 Crypto_Portfolio_Optimizer

A Streamlit-based Machine Learning app that:
- Fetches real-time cryptocurrency data from CoinGecko  
- Performs Exploratory Data Analysis (EDA) and preprocessing  
- Trains ML models (Linear Regression, Random Forest, XGBoost) to predict short-term prices  
- Optimizes an altcoin portfolio based on predictions  
- Backtests the strategy to evaluate performance  

## 📁 Folder Structure
Crypto_Portfolio_Optimizer/
├── app.py
├── requirements.txt
├── data/
│ ├── top_coins.csv
│ ├── processed_data.csv
│ └── ml_results.csv
├── models/
│ ├── linear_model.pkl
│ ├── random_forest_model.pkl
│ └── xgboost_model.pkl
├── utils/
│ ├── data_collection.py
│ ├── preprocessing.py
│ ├── ml_models.py
│ ├── portfolio_optimization.py
│ └── backtesting.py
└── README.md

###  Create and activate a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate   # On macOS/Linux

### Install dependencies
pip install -r requirements.txt

Run the Streamlit app
streamlit run app.py