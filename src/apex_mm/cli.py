"""Backend commands. Additional milestone commands are added only when implemented."""

import json
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main():
    """APEX reproducible backend research."""


@app.command("bench-exchange")
def bench_exchange(
    orders: int = typer.Option(50000, min=1),
    output: Path = Path("artifacts/bench/exchange.json"),
):
    """Measure the integer exchange with labeled synthetic flow."""
    from apex_mm.analytics.exchange_benchmark import benchmark

    typer.echo(json.dumps(benchmark(orders, output), indent=2))


if __name__ == "__main__":
    app()
