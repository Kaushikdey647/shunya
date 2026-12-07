# HTTP settings and errors

`Settings` reads `SHUNYA_API_*` (and the repo `.env` when present). Domain error codes are defined in `shunya.errors` and re-exported here. FastAPI maps `ShunyaError` in `api.exception_handlers`.

Every variable with its default: [Configuration](../configuration.md).

## Settings

::: api.settings
    options:
      show_submodules: false
      heading_level: 3
      members_order: source
      filters:
        - "!^_"

## API error re-exports

::: api.errors
    options:
      show_submodules: false
      heading_level: 3
      members_order: source
      filters:
        - "!^_"
