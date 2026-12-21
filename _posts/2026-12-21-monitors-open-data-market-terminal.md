# Monitors: Building an Institutional-Grade Market Terminal with Open Data

I've been building [Monitors](https://www.monitors4u.app/about), a free market terminal that pulls together the same data professional trading desks use, and puts it in front of anyone who wants to understand the market they're putting money into.

## Why I built this

The people with the best view of markets have always been the ones who could pay for it. A professional desk works from a terminal that costs tens of thousands of dollars a year, a research team that turns raw releases into curves and spreads, and analysts who know which numbers matter. A hobbyist or retail trader, trading their own savings, usually gets a price chart, a headline, and someone else's opinion.

Most of what those desks look at isn't secret. Futures curves, Treasury auctions, CPI components, CFTC positioning, option chains, funding rates, and prediction-market odds are all published, free, by the agencies and exchanges that produce them. What's missing is the work of collecting them, doing the maths, and putting them side by side. That's the gap Monitors is trying to close.

I built it for the individual trader who wants to know *why* the market is moving, not just that it moved: what the curve says about supply, what the Fed is priced to do, where dealers are short gamma, what a large order would really cost. My hope is that putting the same evidence in front of everyone makes for better-informed decisions and a fairer playing field.

## What it is

Monitors is organized into lenses — each one a page of panels covering a single market, grouped under five umbrellas: Macro, Commodities, Events, Trading, and Crypto. A lens on oil sits next to one on rates, which sits next to one on crypto perps or prediction markets. Every panel shows numbers straight from a public source, along with the maths done on top of them: futures curves and carry, implied Fed paths, CPI contributions, dealer gamma, funding rates across venues, pre-trade cost estimates.

Data comes directly from primary sources — central banks, statistical agencies, exchanges, and venues like FRED, CFTC, EIA, Treasury, Cboe, Kalshi, Polymarket, and Deribit — rather than aggregators or scraped commentary. Each panel names its source in its footer.

## Principles

A few rules I held myself to while building this:

- **Free to use.** No subscription, no paid tier. A login is only asked for where a data provider's own terms require it.
- **Primary sources only.** Numbers come from the agencies and venues that publish them, not from someone else's summary of them.
- **Methods in the open.** Every card explains how it's calculated, so you can check the work instead of taking it on trust. There's no AI making buy or sell calls — the aim is to inform, not to tell anyone what to trade.
- **Built like a professional tool.** A command bar with mnemonics, keyboard shortcuts, a dashboard that holds the cards you pin from any monitor, and panes that split and resize side by side.

## Try it out

You can explore the live app and read more about the project's data sources and methodology at [monitors4u.app/about](https://www.monitors4u.app/about). It's an ongoing project — new lenses and cards are still being added.
