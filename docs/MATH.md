# Decision-engine mathematics

Each formula names its code. Known answers are tested in `tests/test_decision_math.py`.
Time is in years (252 trading days) unless stated; `N` is the standard normal CDF.

## 1. Fair value (`decision/kalman.py`)

    x[t+dt] = x[t] + mu*dt + w,  w ~ N(0, sigma^2 dt)
    y[t]    = x[t] + v,          v ~ N(0, R)

`x` is a log price. Predict `P- = P + sigma^2 dt`, gain `K = P-/(P- + R)`, update
`x += K e`, `P = (1-K) P-`, where `e = y - x-` has variance `P- + R`. The level starts
diffuse (the first observation sets it). The stationary prior variance with step noise
`Q` solves `p^2 - Qp - QR = 0`, so `p = (Q + sqrt(Q^2 + 4QR))/2`; for `Q=1, R=4` the gain
is 0.390388. `sigma` and `R` maximize the innovation likelihood on training data; the
standardized innovations get a Ljung-Box test. Market making observes the log microprice.

**Filtering is not an edge.** For daily prices of liquid stocks `R` is tiny, so the fair
value is almost the last price. Only a validated drift can give a trade positive value.

## 2. Drift (`decision/drift.py`)

With `mu ~ N(0, tau^2)` and an estimate `mu_hat ~ N(mu, se^2)`, the posterior mean is
`mu_hat tau^2/(tau^2+se^2)` and its variance `tau^2 se^2/(tau^2+se^2)`. `tau` maximizes
the marginal likelihood `mu_hat ~ N(0, tau^2 + se^2)` over training estimates and may be 0.
Signals without a passed holdout contribute zero drift. Several validated signals are
combined by precision, assuming independent errors.

## 3. Touch probability and value after a fill (`decision/touch.py`)

Price is geometric Brownian motion, `E[S_h] = S e^{mu h}`, `nu = mu - sigma^2/2`. For a buy
limit `L < S`, `b = ln(L/S)`, the reflection principle with a change of drift gives

    P(touch) = N((b - nu h)/(sigma sqrt h)) + exp(2 nu b/sigma^2) N((b + nu h)/(sigma sqrt h))

A sell limit is the mirror image (`b -> -b`, `nu -> -nu`).

**Value after a touch.** At the touch time `T` the price is exactly `L` and, by the strong
Markov property, restarts there: `E[S_h | touch] = L E[e^{mu(h-T)} | T <= h]`. Using the
stock as numeraire (`Q` has drift `mu + sigma^2`),

    E[S_h ; touch] = S e^{mu h} Q(touch),   E[S_h | touch] = S e^{mu h} Q(touch)/P(touch).

With `mu = 0`, `E[S_h | touch] = L`: a filled order is worth what it cost, for every `L`,
`sigma` and `h`. **No choice of limit price creates value without a drift.** Using the
unconditional mean `S` instead would show a false gain of `S/L - 1`.

A touch is an upper bound on a fill. The engine requires the midpoint to pass the limit by
`through_ticks`, so zero-drift limit orders are slightly negative rather than zero.

## 4. Decision rule (`decision/engine.py`)

    buy_edge  = 1e4 (E[F]/ask - 1) - costs(entry, exit, exit half-spread)
    sell_edge = 1e4 (1 - E[F]/bid) - costs(sell)
    limit_EV  = P(fill) (1e4 (E[F|fill]/L - 1) - costs) + (1 - P(fill)) * value_if_unfilled

`E[F] = mid * exp(drift)`. Measuring against the ask already charges the entry half-spread,
so it never appears as a cost component; the exit half-spread does, because `E[F]` is a
midpoint. Act only if `edge > min_edge + z se(edge)`. `se` propagates the posterior
variance of the drift. For limits, value and `se` are the mean and standard deviation of
`limit_EV` over 21 equal-probability nodes of the drift posterior: a limit fills more often
exactly when the true drift is worse, and a linearized `se` can vanish at some prices. `se`
is parameter uncertainty, not price risk (reported separately).
With no validated signal the engine claims exactly zero drift, so `se = 0` means "no claim",
not "certain". The WAIT ticket reports the drift that would be needed. It also reports the
flipping ask, valid only if fair value stayed put while the ask fell; under a random walk
a falling price moves fair value down with it.

## 5. Market making (`baselines/policies.py`, `simulator/hawkes.py`)

    reservation = mid - q gamma sigma^2 tau
    half_spread = gamma sigma^2 tau/2 + ln(1 + gamma/k)/gamma + maker_fee
    fee_in_ticks = fee_bps 1e-4 price/tick_size

A fill at distance `d` earns `d - fee` instead of `d`, with intensity `A e^{-k d}`.
Substituting `d' = d - fee` gives the no-fee problem with `A' = A e^{-k fee}`. The optimal
distance of the approximate solution does not depend on `A`, so the fee is added one for
one. With wide fees most quotes never fill: no trade beats a losing trade.

On recorded BTC/USD most orders stop at the touch, so the reach of orders has two parts:
`touch` is the rate at distances up to `d0`, and `A e^{-k d}` is fitted to the orders that go
further. `k` in the quotes above is the second one.

Fill forecast for a quote at distance `d` over `T` seconds, ignoring the queue: `arrival`
`1 - exp(-rate(d) T)`, `touch` `2 N(-d / (sigma sqrt(T)))` for a driftless mid, or `either`.
Training probes pick one; its calibration is measured on later windows. All three ignore the
queue ahead, so they lean high.

Trades arrive with intensity `base + sum alpha e^{-beta (t - t_i)}`, `alpha/beta < 1`,
simulated by Ogata thinning. If the model is right the compensator increments are iid
`Exp(1)` (time rescaling), checked with a KS test. Parameters come from the first 70% of the
sample; the model is kept only if its likelihood on the rest beats Poisson's.
KS p-values are approximate because parameters are estimated.

## 6. Goal odds (`decision/goal.py`)

`P(wealth reaches G by h)` is the sell-side touch probability with `mu = Sharpe * vol` and a
zero risk-free rate. Monte Carlo multiplies per-step bridge survival probabilities
`1 - exp(-2 (g-x)(g-x')/(vol^2 dt))`; monthly contributions are paid at month ends except
the last. Drawdown is measured on investment return, excluding contributions, with
sampled bridge extremes in each half-day step.

## 7. Sizing (`decision/sizing.py`)

`f = 0.25 mu/sigma^2` on the annualized posterior drift, then in order: 10% position cap,
100% equity cap, cash, volatility limit, and costs at most 25% of expected gross edge. A
15% drawdown stops new buys until a manual reset. The binding limit is named. Limits
above a quarter Kelly or above 100% equity are rejected by the code.
