#!/usr/bin/env python3
"""Asyncio TCP delay proxy for emulating peer-link latency between CometBFT nodes.

Each directed peer link (i -> j) is a listening port that forwards to node j's
P2P port. Every chunk in each direction is released after a log-normal one-way
delay (median d, sigma 0.5), never before the previous chunk (TCP order kept).

Usage: delay_proxy.py SPEC.json   where SPEC = {"median_ms":20, "sigma":0.5,
        "links":[[listen_port, target_port], ...], "seed": 0}
"""
import asyncio
import json
import math
import random
import sys
import time


async def pump(reader, writer, med, sigma, rng):
    q: asyncio.Queue = asyncio.Queue()
    last = 0.0

    async def sender():
        while True:
            t, data = await q.get()
            if data is None:
                break
            now = time.monotonic()
            if t > now:
                await asyncio.sleep(t - now)
            writer.write(data)
            await writer.drain()
        writer.close()

    task = asyncio.create_task(sender())
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            d = med * math.exp(sigma * rng.gauss(0, 1))
            last = max(last, time.monotonic() + d)
            q.put_nowait((last, data))
    except (ConnectionResetError, BrokenPipeError):
        pass
    q.put_nowait((0, None))
    await task


async def main(spec):
    med = spec["median_ms"] / 1000.0
    sigma = spec.get("sigma", 0.5)
    rng = random.Random(spec.get("seed", 0))

    def handler_for(target):
        async def handle(cr, cw):
            try:
                tr, tw = await asyncio.open_connection("127.0.0.1", target)
            except OSError:
                cw.close()
                return
            await asyncio.gather(pump(cr, tw, med, sigma, rng), pump(tr, cw, med, sigma, rng),
                                 return_exceptions=True)
        return handle

    servers = [await asyncio.start_server(handler_for(t), "127.0.0.1", lp) for lp, t in spec["links"]]
    print(f"proxy up: {len(servers)} links, median {spec['median_ms']} ms", flush=True)
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main(json.load(open(sys.argv[1]))))
