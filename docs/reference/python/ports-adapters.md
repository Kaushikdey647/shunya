# Ports and adapters

Protocols stay importable without pulling a concrete engine. [ADR 001](../adr-001-architecture-layers.md) is the layering decision. The HTTP worker calls `FinBTBacktestEngine`, which delegates to `FinBT`.

## Backtest port

::: shunya.ports.backtest_engine
    options:
      show_submodules: false
      heading_level: 3
      members_order: source
      filters:
        - "!^_"

## FinBT adapter

::: shunya.adapters.finbt_engine
    options:
      show_submodules: false
      heading_level: 3
      members_order: source
      filters:
        - "!^_"
