from dataclasses import dataclass

import numpy as np

# volatility, drift, half spread, depth scale, market arrival rate, mean buy bias
REGIMES = {
    "stable": (0.50, 0, 1, 4, 1.8, 0),
    "trend": (0.75, 0.50, 2, 4, 2.4, 0.22),
    "volatile": (2.2, 0, 3, 3, 3.2, 0),
    "crisis": (2.6, -0.25, 5, 1, 3.4, -0.15),
}
STRESSES = ("flash", "spike", "disappear", "toxic", "delay", "concentration", "transition")


@dataclass(frozen=True)
class Frame:
    center: int
    half: int
    bids: int
    asks: int
    flow: list[tuple[int, str, int]]


def tape(
    rng: np.random.Generator,
    steps: int,
    regime: str,
    multiplier: float,
    parameters: dict | None = None,
) -> list[Frame]:
    calibration = REGIMES | (parameters or {})
    frames = [Frame(10000, 1, 4, 4, [])]
    center, pressure, state = 10000.0, 0.0, "stable"
    direction = rng.choice([-1, 1])
    for i in range(steps):
        active = steps // 3 <= i < 2 * steps // 3
        if regime == "switching":
            if rng.random() < 0.09:
                state = rng.choice(list(REGIMES))
        elif regime == "transition":
            state = "stable" if i < steps // 3 else ("trend" if active else "volatile")
        else:
            state = regime if regime in REGIMES else "stable"
        if active and regime in ("flash", "disappear", "spike"):
            state = "volatile" if regime == "spike" else "crisis"
        sigma, drift, half, depth, rate, bias = calibration[state]
        pressure = float(np.clip(0.72 * pressure + rng.normal(0, 0.18), -0.6, 0.6))
        shock = -18 if regime == "flash" and i == steps // 3 else 0
        center = max(
            100, center + rng.normal(0, sigma * multiplier) + direction * drift + pressure + shock
        )
        prob = np.clip(0.5 + pressure * 0.45 + bias * direction, 0.05, 0.95)
        if active and regime in ("toxic", "concentration"):
            prob = 0.95
            if regime == "toxic":
                center += 1.6
        flow = sorted(
            (
                int(rng.integers(1, 900)),
                "buy" if rng.random() < prob else "sell",
                int(rng.integers(1, 6)),
            )
            for _ in range(rng.poisson(rate))
        )
        frames.append(
            Frame(
                round(center),
                half,
                max(1, round(depth * (1 + pressure))),
                max(1, round(depth * (1 - pressure))),
                flow,
            )
        )
    return frames
