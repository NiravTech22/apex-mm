"""Decision tickets: one JSON document and the same content as readable text."""

NOTE = "Research output, not investment advice. No order has been placed."
ACTIONS = ("WAIT", "BUY_NOW", "SELL_NOW", "LIMIT_BUY", "LIMIT_SELL")


def _number(value, digits=2, suffix="") -> str:
    return "n/a" if value is None else f"{round(value, digits) + 0.0:,.{digits}f}{suffix}"


def render(ticket: dict) -> str:
    price, size, edge = ticket["price"], ticket["size"], ticket["expected"]
    fill, evidence = ticket["fill"], ticket["evidence"]
    rows = [("Action", f"{ticket['action']}  {ticket['symbol']}  as of {ticket['as_of']}"),
            ("Reason", ticket["reason"]),
            ("Price", (f"bid {_number(price['bid'])} / ask {_number(price['ask'])}, limit "
                       f"{_number(price['limit'])}, quote {price['quoted_at'] or 'n/a'} "
                       f"(age {_number(price['quote_age_seconds'], 1, ' s')}), expires "
                       f"{price['expiry'] or 'n/a'}")),
            ("Size", (f"{size['shares']} shares, notional {size['notional']} "
                      f"{size['currency']}, binding: {size['binding']}")),
            ("Expected", (f"best option {edge['option'] or 'n/a'}: edge "
                          f"{_number(edge['edge_bps'], 1)} bps "
                          f"({_number(edge['edge_dollars'])} {size['currency']}), standard error "
                          f"{_number(edge['se_bps'], 1)} bps, P(edge > 0) = "
                          f"{_number(edge['p_positive'], 3)}")),
            ("", (f"validated drift {_number(edge['drift_bps'], 1)} bps over "
                  f"{edge['horizon_days']} days; price risk (1 sd) "
                  f"{_number(edge['price_sd_bps'], 0)} bps")),
            ("Costs", "; ".join(f"{k} {v:.2f}" for k, v in ticket["costs"].items() if v)
             + (f"; total {ticket['costs_total_bps']:.2f} bps (entry half-spread is in the ask)"
                if ticket["costs"] else "n/a")),
            ("Fill", (f"P(fill) = {_number(fill['probability'], 3)}, E[value | fill] = "
                      f"{_number(fill['value_given_fill'])}"))]
    for item in evidence:
        rows.append(("Evidence", (f"{item['signal']}: {item['status']}, holdout run "
                                  f"{item['holdout_run_id'] or 'none'}, sample "
                                  f"{item['n'] or 'none'}")))
    rows += [("Would change", ticket["would_change"]), ("Note", ticket["note"])]
    return "\n".join(f"{label + ':' if label else '':<14}{text}" for label, text in rows) + "\n"
