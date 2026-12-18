# Documentation site

The site at **[kaushikdey647.github.io/shunya](https://kaushikdey647.github.io/shunya/)** is built with [MkDocs](https://www.mkdocs.org/) and [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/). Sources are in `docs/`; navigation and plugins in `mkdocs.yml`.

## Build locally

```bash
uv sync --group docs --extra api
uv run mkdocs serve           # live preview, usually http://127.0.0.1:8000
uv run mkdocs build --strict  # what CI runs; output in site/ (gitignored)
```

`--extra api` is needed because the Python reference pages import `api.*` through mkdocstrings. Strict mode turns every warning (broken link, page missing from disk) into a failure.

## Structure

The nav follows Diátaxis:

| Section | Folder | Content |
|---------|--------|---------|
| Get started | `docs/get-started/` | install, quickstart |
| Concepts | `docs/concepts/` | how the system works and why |
| How-to guides | `docs/how-to/` | task steps |
| Reference | `docs/reference/` | CLI, env vars, schema, HTTP, generated Python API (`docs/reference/python/`) |
| Roadmap | `docs/roadmap.md` | planned work, linked to milestones |

`docs/internal/` is excluded from the build. Describe only what the code does today; planned features go on the Roadmap.

## Add or move a page

1. Create the Markdown file in the matching folder.
2. Add it to `nav:` in `mkdocs.yml`; pages not in the nav are built but unreachable from the sidebar.
3. Use relative links to `.md` files (`../reference/cli.md`); strict mode fails on targets that don't exist.
4. Run `uv run mkdocs build --strict`.

Python reference pages are generated from docstrings with `::: module.path` blocks (mkdocstrings, Google style). Fix the docstring, not the page.

## Diagrams and math

- **Mermaid:** fenced ` ```mermaid ` blocks, rendered by the `mermaid2` plugin from the vendored `docs/javascripts/mermaid.min.js` (v10.4.0), so strict builds don't fetch it. The `pymdownx.superfences` custom fence in `mkdocs.yml` keeps the highlighter from swallowing these blocks.
- **Architecture UML (draw.io + SVG):** curated models in `docs/diagrams/model/*.yaml`. Generate the multi-page `docs/diagram.drawio` and site SVGs with:

  ```bash
  uv run python scripts/diagrams/generate.py --check   # symbols resolve
  uv run python scripts/diagrams/generate.py           # writes drawio + docs/diagrams/*.svg
  ```

  Prefer system Graphviz `dot` when installed (orthogonal edges); otherwise a pure-Python layered layout is used. Embed the SVGs from [Architecture diagrams](../concepts/architecture-diagrams.md); edit models (not hand-tuned coordinates) when the code changes.
- **Math:** `\(...\)` and `\[...\]` via Arithmatex; needs `docs/javascripts/mathjax.js` and the MathJax script in `extra_javascript`.

## Publishing

`.github/workflows/docs.yml` (**Deploy documentation**) runs on pushes to `main` that touch `docs/`, `mkdocs.yml`, `shunya/`, `api/`, `pyproject.toml` or `uv.lock` (or manually): `uv sync --frozen --group docs --extra api`, `mkdocs build --strict`, adds `site/.nojekyll`, and deploys `site/` to GitHub Pages.

**Settings → Pages → Source** must be **GitHub Actions**. With "Deploy from a branch", GitHub runs Jekyll over the raw Markdown and you get an unstyled page without the sidebar. After switching, re-run the workflow and hard-refresh.
