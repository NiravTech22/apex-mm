# APEX

APEX scans [Kalshi](https://kalshi.com) for two things:

- **Arbitrage:** a basket of contracts that makes money in every possible outcome, after fees.
- **Mispricing:** a single contract that costs less than your best estimate of its value.

It is a research tool. It reads public data, holds no credentials and has no code that places orders.

**Status:** the engine passes its tests on made-up markets. **It has not yet run against live
Kalshi data**, so there is no evidence so far that it finds real, tradable profit.

## Try it

Setup is the same as [before](docs/MARKET_MAKING.md#run-locally). Then:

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
