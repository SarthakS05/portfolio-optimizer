import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
START_DATE = '2020-01-01'
END_DATE = '2025-01-01'
RISK_FREE_RATE = 0.01
NUM_PORTFOLIOS = 10000

def _fetch_data(self):
    df = yf.download(self.tickers, start=self.start_date, end=self.end_date)
    # Try to get 'Adj Close' if available, else fallback to 'Close'
    if ('Adj Close' in df.columns.get_level_values(0)):
        price = df['Adj Close']
    else:
        price = df['Close']
    return price.dropna()

def _calculate_returns(self):
    return self.data.pct_change().dropna()

def simulate_portfolios(self, num_portfolios=10000):
    results = {
        'returns': [],
        'volatility': [],
        'sharpe': [],
        'weights': []
    }
    for _ in range(num_portfolios):
        weights = np.random.dirichlet(np.ones(len(self.tickers)), size=1)[0]
        port_return = np.dot(weights, self.expected_returns)
        port_volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = (port_return - self.risk_free_rate) / port_volatility
        results['returns'].append(port_return)
        results['volatility'].append(port_volatility)
        results['sharpe'].append(sharpe)
        results['weights'].append(weights)
    return results

def get_optimal_portfolios(self, results):
    max_sharpe_idx = np.argmax(results['sharpe'])
    min_vol_idx = np.argmin(results['volatility'])
    return {
        'max_sharpe': {
            'return': results['returns'][max_sharpe_idx],
            'volatility': results['volatility'][max_sharpe_idx],
            'sharpe': results['sharpe'][max_sharpe_idx],
            'weights': results['weights'][max_sharpe_idx]
        },
        'min_volatility': {
            'return': results['returns'][min_vol_idx],
            'volatility': results['volatility'][min_vol_idx],
            'sharpe': results['sharpe'][min_vol_idx],
            'weights': results['weights'][min_vol_idx]
        }
    }

results = simulate_portfolios(NUM_PORTFOLIOS)
optimal = get_optimal_portfolios(results)

returns = np.array(results['returns'])
volatility = np.array(results['volatility'])
sharpe = np.array(results['sharpe'])
weights = np.array(results['weights'])

plt.figure(figsize=(10, 7))
scatter = plt.scatter(volatility, returns, c=sharpe, cmap='viridis', alpha=0.6, edgecolor='k')
plt.colorbar(scatter, label='Sharpe Ratio')

plt.scatter(optimal['max_sharpe']['volatility'], optimal['max_sharpe']['return'],
            color='red', marker='*', s=300, label='Max Sharpe Ratio')
plt.scatter(optimal['min_volatility']['volatility'], optimal['min_volatility']['return'],
            color='blue', marker='*', s=300, label='Min Volatility')

plt.title('Efficient Frontier - Smart Portfolio Optimizer')
plt.xlabel('Volatility (Risk)')
plt.ylabel('Expected Return')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

print("\nOptimal Portfolio Weights:")
print("Max Sharpe Ratio Portfolio:")
for ticker, weight in zip(TICKERS, optimal['max_sharpe']['weights']):
    print(f"  {ticker}: {weight:.2%}")
print("\nMin Volatility Portfolio:")
for ticker, weight in zip(TICKERS, optimal['min_volatility']['weights']):
    print(f"  {ticker}: {weight:.2%}")

plt.show()