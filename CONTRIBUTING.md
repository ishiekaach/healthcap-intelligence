# Contributing

## Development setup

1. Use Python 3.11 or newer.
2. Create and activate a virtual environment.
3. Install the package with `pip install -e ".[dev,analytics,dashboard]"`.
4. Copy `.env.example` to `.env` and add credentials locally when needed.

## Engineering conventions

- Keep source code in `src/healthcap/`; notebooks are for exploration, not core logic.
- Add type hints to public functions.
- Write docstrings that explain purpose, parameters, return values, and important assumptions.
- Prefer small functions with one clear responsibility.
- Raise specific exceptions with actionable messages.
- Do not silently fill missing financial or economic observations.
- Make date ranges, frequencies, units, and transformations explicit.
- Never commit credentials, raw private-company data, or licensed datasets.
- Add tests for new calculations, edge cases, and failure paths.

## Before submitting changes

```bash
ruff check .
ruff format --check .
pytest
```

Financial calculations should include hand-checkable test cases. Statistical analysis should document its assumptions and limitations.
