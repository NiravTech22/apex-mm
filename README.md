# APEX

APEX has two parts: a daily outlook for mid-cap stocks, and a scanner for prediction markets.
Neither places orders.

## Install

With Python 3.12, from the project folder (a full install adds PyTorch for the older work):

```bash
pip install --no-deps -e .
pip install -r requirements-lite.txt
```

For an always-on Raspberry Pi, see [pi/README.md](pi/README.md).

## Stocks

```bash
apex-mm stocks update     # download daily prices (free Alpaca data keys needed)
apex-mm stocks outlook    # price ranges for the next 1, 5 and 21 trading days
apex-mm stocks score      # were past ranges right?
apex-mm stocks plan --usdcad 1.40   # trades that bring your portfolio inside your rules
```

Put tickers in [configs/watchlist.txt](configs/watchlist.txt), or pass the holdings CSV of a
mid-cap fund such as IJH with `--watchlist`. Set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` first.

APEX gives a range for every stock. It says up or down **only if** a signal (insider buying or
momentum) has passed `apex-mm backtest` on real data. None has yet, so expect "no direction".
The free data covers one exchange, so closes on thinly traded stocks can differ slightly from
official ones.

### Portfolio plan

Copy [configs/holdings.example.csv](configs/holdings.example.csv) to `data/private/holdings.csv`,
which git ignores, and enter your real holdings. Set your limits in
[configs/plan.yaml](configs/plan.yaml). The plan lists exact trades, which you place yourself.

- It sells only what breaks a limit, and trims tax-sheltered accounts first.
- It puts the money into broad funds, in the same account, weighing risk against fees.
- It buys a single stock only if a signal for it passed testing on real data.

The output applies your rules. It is not professional advice and does not calculate tax.

## Prediction markets

APEX scans [Kalshi](https://kalshi.com) for two things:

- **Arbitrage:** a basket of contracts that makes money in every possible outcome, after fees.
- **Mispricing:** a single contract that costs less than your best estimate of its value.

The Kalshi scanner reads public data and holds no credentials.

**Status:** the scanner passes its tests on made-up markets. **It has not yet run against live
Kalshi data**, so there is no evidence so far that it finds real, tradable profit.

## Try it

```bash
apex-mm kalshi demo       # offline, made-up markets with known answers
apex-mm kalshi probe      # check that live data still matches the expected format
apex-mm kalshi scan       # scan every open event once
make dashboard            # view saved scans
```

| Command | What it answers |
|---|---|
| `scan` | Is there a basket that cannot lose, and is it still there seconds later? |
| `record`, then `replay` | Would every leg have filled a few seconds after it was spotted? |
| `mispricing` | Which quotes disagree with related quotes, a volatility model, or my forecasts? |
| `touch`, `average` | How likely is it to touch a price, or for a monthly average to beat a level? |
| `history`, then `calibrate` | Are prices wrong on average, and does that hold on later events? |

## The idea

A contract pays $1 or $0, so its price behaves like a probability. Related contracts have to agree:
"above 110" can never be likelier than "above 100". When quotes break a rule like that by more than
the fees, some basket profits whatever happens.

APEX does not hard-code those patterns. It lists every way an event can settle, then solves an
integer program for the basket with the best worst case. If none beats zero, the prices are
consistent with some set of probabilities, and there is no arbitrage. [Maths and limits](docs/KALSHI.md)

## Fees decide most cases

Every basket is priced separately at each venue in [configs/kalshi.yaml](configs/kalshi.yaml).

| Venue | Fee to buy one 50-cent contract |
|---|---:|
| Direct Kalshi member | 1.75 cents |
| Canada, through Wealthsimple or Interactive Brokers | 2 cents at any price |

Kalshi's agreement lists Canada as restricted, so Canadians go through those dealers, which offer
only some economic, financial and climate contracts. The Canadian figures come from press reports
in October 2026. Check your dealer's current schedule and edit the file if it differs.

## What can still go wrong

- **Partial fills.** Orders fill one at a time. If one leg misses, you hold an ordinary bet.
- **Contract wording.** Two similar contracts can use different sources or cut-off times. Read the
  rules printed with each result.
- **Unusual settlements.** A voided or disputed market may not pay $1 or $0.
- **Competition.** Obvious gaps are likely to be taken quickly by faster traders.

## Earlier work

The reinforcement-learning market maker, insider-purchase alerts and account analysis still work:
see [MARKET_MAKING](docs/MARKET_MAKING.md), [SIGNALS](docs/SIGNALS.md) and [accounts](docs/accounts.md).
Development history is in [PROGRESS](docs/PROGRESS.md) and [DECISIONS](docs/DECISIONS.md).
