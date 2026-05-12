import csv, sys
from pathlib import Path
sys.path.insert(0, '.')
from app.data.indicators import ema, rsi, ema_crossover

closes = []
with open('data/historical/BTC-GBP-1h.csv') as f:
    reader = csv.DictReader(f)
    for row in reader:
        closes.append(float(row['close']))

fast = ema(closes, 12)
slow = ema(closes, 26)
rsi_vals = rsi(closes, 14)

# For each bullish crossover, what was RSI at that candle?
rsi_at_crossover = []
for i in range(1, len(closes)):
    if any(v is None for v in [fast[i], slow[i], rsi_vals[i]]):
        continue
    cross = ema_crossover(fast[:i+1], slow[:i+1])
    if cross == 'bullish':
        rsi_at_crossover.append(rsi_vals[i])

if rsi_at_crossover:
    rsi_at_crossover.sort()
    print(f'Bullish crossovers: {len(rsi_at_crossover)}')
    print(f'RSI at crossover — min: {rsi_at_crossover[0]:.1f}')
    print(f'RSI at crossover — 5th pct: {rsi_at_crossover[int(len(rsi_at_crossover)*0.05)]:.1f}')
    print(f'RSI at crossover — median: {rsi_at_crossover[len(rsi_at_crossover)//2]:.1f}')
    print(f'RSI at crossover — max: {rsi_at_crossover[-1]:.1f}')
    print(f'RSI < 35 at crossover: {sum(1 for r in rsi_at_crossover if r < 35)}')
    print(f'RSI < 45 at crossover: {sum(1 for r in rsi_at_crossover if r < 45)}')
    print(f'RSI < 50 at crossover: {sum(1 for r in rsi_at_crossover if r < 50)}')
