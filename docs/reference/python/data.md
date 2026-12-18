# Data access

Generated from the public `shunya.data` package: panels, calendars, market-data providers, and fundamentals. Routing types live on [Market data contracts](market-data.md); the storage model is in [Data model](../../concepts/data-model.md).

::: shunya.data
    options:
      show_submodules: false
      heading_level: 2
      members_order: source
      filters:
        - "!^_"

## Date values

Public loaders accept any `DateLike` (`str`, `date`, `datetime`, `pd.Timestamp`) and convert once at the boundary with `to_session_date`; a reversed `DateRange` raises before any download.

::: shunya.time.types
    options:
      heading_level: 3
      members_order: source
