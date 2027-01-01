# How the Kalshi engine works

## 1. List the outcomes

An event is a set of states. Each state fixes which contracts pay $1.

| Event | States used |
|---|---|
| Numeric strikes on one underlying | One value from each region the strikes create, plus each strike |
| Flagged mutually exclusive | Each contract winning, plus none winning |
| Anything else | Each contract alone |
| Your `relations` in the config | Every combination your rules allow |

When something is uncertain the engine keeps extra states. That can hide an arbitrage, but cannot
create one. Two examples:

- Kalshi promises that *at most* one contract wins, not that one must. "None" therefore stays, and
  buying every YES is not treated as safe unless strikes prove the event is covered.
- "70 to 71" and "72 or more" leave 71.5 uncovered. If the rules say only whole numbers can occur,
  add that series to `settlement_grid`.

Contracts share a ladder only if their rules match word for word apart from the strike, and they
close together.

## 2. Solve for the best worst case

For buys `q_i` at all-in cost `c_i` with payoff `A_si` in state `s`:

```text
maximise    t - h * sum(c_i q_i)
subject to  sum(A_si q_i) - sum(c_i q_i) >= t    for every state s
            sum(c_i q_i) <= capital
            0 <= q_i <= displayed size,  whole contracts
```

`t` is the guaranteed profit. `h` is what the cash would earn elsewhere until settlement, so a tiny
gain locked up for a year is skipped. Buying NO stands in for selling YES.

This is the fundamental theorem of asset pricing on a finite set: `t > 0` is possible exactly when
no probabilities over the states fit the quoted prices. The test suite checks both directions:
prices built from real probabilities never trigger it, and small cases match brute force.

The solver uses floating point, so its answer is recomputed in exact decimals with cash rounding
before it is reported.

## 3. Fees

Kalshi's taker fee is `0.07 * M * C * P * (1 - P)`, with multiplier `M` set per series (and
sometimes per event). At a given price it is linear in contracts, so it fits in the program. A
venue with `flat_per_contract` uses that instead. Series whose fee formula is unknown are skipped
at the `kalshi` venue. Sources: [fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf),
[rounding](https://docs.kalshi.com/getting_started/fee_rounding).

## 4. Scan, confirm, replay

`scan` uses displayed best prices to rule out most events, downloads full books for the rest, waits
`confirm_seconds` and checks again. Only baskets seen twice are "confirmed". Legs whose books were
read more than `max_skew_seconds` apart are dropped. Books are requested in batches so related
prices share a moment; if Kalshi refuses batches without a key, APEX reads them one at a time and
baskets with very many legs are dropped.

Requests run at 8 a second. Kalshi's [Basic tier](https://docs.kalshi.com/getting_started/rate_limits)
allows 20, but the page does not give a limit for requests without a key. Repeating scans and
recordings pause during [weekly maintenance](https://docs.kalshi.com/getting_started/maintenance_and_pauses),
Thursday 3 to 5 AM Eastern. Real outcomes are used only once a market is
[finalized](https://docs.kalshi.com/getting_started/market_lifecycle), since a result can be disputed.

Runs are saved with their raw inputs, so `apex-mm reproduce RUN_ID` recomputes them. A very wide
event can hit the solver's 5-second limit and then differ between machines.

`replay` is the honest test. It sees a basket in one recording, trades it in a later one, and values
missing legs at their worst outcome. It is still optimistic in two ways: it assumes nobody else took
the same offers, and that all legs reach the exchange at the same time.

## 5. Mispricing

- **Consistency** finds the nearest set of prices that one probability distribution could produce.
  A gap shows which quote disagrees with its neighbours. It does not show who is right.
- **Volatility model** (`--spot`, `--vol`) prices "above K at time T" with a driftless lognormal.
  Real markets have fatter tails, so doubt its extreme strikes most. It does not suit contracts
  that settle on an average or on whether a level is touched.
- **Your forecasts** come from a CSV: `ticker,probability,stderr,as_of,source`. Stale rows are
  ignored.

A signal needs `p - z * stderr - cost >= 1 cent`. Size is a quarter of the Kelly fraction
`(p - c) / (1 - c)`, using that reduced `p`, capped at 5% of bankroll per contract. The bets are
then simulated together and shrunk if needed, as described next.

## 6. Monte Carlo

`mispricing` draws 50,000 futures for all suggested bets at once. Within an event the settlement
states keep outcomes consistent. Between events, shared normal factors make bets win and lose
together, more strongly inside one series. Every size is cut by the same factor until a 1-in-100
bad case costs at most 10% of the bankroll. That check assumes the market is right and you are
wrong. The correlations are assumptions in `configs/kalshi.yaml`, not estimates from data.

`touch` simulates daily fat-tailed steps and adds the chance of a touch between closes with a
Brownian bridge, which is exact for a bell curve and approximate for fat tails. `average` simulates
the remaining days around a mean you supply, with carry-over from one day to the next. Both report
95% simulation error, which does not include the chance that your inputs are wrong.

## 7. Calibration

`history` stores the quote a fixed time before close. Markets that can close early are dropped,
because their closing time is known only in hindsight. `calibrate` then:

1. sorts events by date and looks for rules on the first 60%;
2. resamples whole events, since strikes on one outcome are not independent;
3. raises the bar for having tried many price ranges;
4. tests surviving rules on the last 40%.

Only `"survives": true` means a rule held on data it had not seen. Even then, one good test is weak
evidence. `history` covers only markets still on the live endpoint; older ones need Kalshi's
separate historical endpoints, which are not implemented.

## Not modelled

Resting orders and maker fees, currency conversion, exit before settlement, collateral netting,
combo markets, and settlements other than $1 or $0.
