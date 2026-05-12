import ccxt.async_support as ccxt, asyncio
async def test():
    k = ccxt.kraken()
    t = await k.fetch_ticker('BTC/GBP')
    print(t['last'])
    await k.close()
asyncio.run(test())
