import asyncio, aiohttp
async def test():
    async with aiohttp.ClientSession() as s:
        async with s.get('https://api.kraken.com/0/public/Time') as r:
            print(r.status, await r.json())
asyncio.run(test())
