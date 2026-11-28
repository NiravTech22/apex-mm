"""Portfolio domain: optimizer challengers arrive with W2 (step 4); none are registered yet."""

from pathlib import Path
from typing import ClassVar

from apex_mm.challenge.harness import Challenger, Domain, domain


@domain("portfolio")
class PortfolioDomain(Domain):
    champions: ClassVar[dict[str, Challenger]] = {"v03_optimizer": Challenger("v03_optimizer", "the M7 optimizer set", {})}
    challengers: ClassVar[dict[str, Challenger]] = {}

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        raise ValueError("no portfolio challengers are implemented yet")
