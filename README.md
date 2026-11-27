# HealthCap Intelligence

A reproducible quantitative research platform for studying macroeconomic conditions, financial markets, and healthcare-sector companies.

**Project status:** Initial foundation (v0.1.0). Data connectors and analytics are being developed incrementally.

## Research objective

The initial research application investigates how macroeconomic and financial-market conditions relate to healthcare-sector performance and the financing environment for healthcare companies.

The platform is designed to keep three concerns separate:

1. **Data engineering:** retrieve, validate, normalize, and store observations.
2. **Quantitative analysis:** calculate returns, risk statistics, correlations, and econometric models.
3. **Research interpretation:** document hypotheses, limitations, and evidence without confusing correlation with causation.

The core Python package is intended to be reusable for other sectors and asset classes.

## Planned capabilities

- Retrieve macroeconomic time series from the FRED API.
- Retrieve historical market prices for configurable equity and ETF tickers.
- Validate inputs, dates, units, and missing observations.
- Calculate returns, realized volatility, drawdowns, and rolling correlations.
- Align market and macroeconomic observations at explicitly selected frequencies.
- Run transparent statistical analyses with documented assumptions.
- Integrate a user-maintained healthcare company research dataset.
- Present results through a Streamlit research dashboard.
- Run automated tests and code-quality checks in GitHub Actions.

## Current implementation

The initial package includes environment configuration, centralized logging, FRED and market-price clients, time-series validation and alignment, return and risk calculations, correlation analysis, and OLS regression with optional heteroskedasticity/autocorrelation-consistent (HAC) inference.

No private-company financial values are fabricated or inferred. Healthcare company data will be sourced, attributed, and reviewed separately. Missing values remain missing unless a documented method justifies treatment.

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/ishiekaach/healthcap-intelligence.git
cd healthcap-intelligence

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -e ".[dev,analytics]"

cp .env.example .env
pytest
```

A FRED API key is optional for local unit tests. To retrieve FRED data, add your key to `.env`:

```dotenv
HEALTHCAP_FRED_API_KEY=your_key_here
```

Never commit API keys, credentials, or private research data.

## Project layout

```text
src/healthcap/
├── analytics/       # Returns, risk, correlations, econometric models
├── data/            # External data clients and validation
├── processing/      # Cleaning and time-series alignment
├── config.py        # Typed application settings
└── logging_config.py
tests/               # Unit and integration tests
configs/             # Non-secret application configuration
```

## Data and research principles

- Preserve source metadata and observation dates.
- Make frequency conversion and missing-data treatment explicit.
- Avoid look-ahead bias in time-series analysis.
- Distinguish nominal values from inflation-adjusted values.
- Treat estimated private-company data as estimates, not reported facts.
- Report sample sizes and uncertainty alongside statistical results.
- Interpret associations cautiously; observational analysis alone does not establish causality.

## Development

```bash
pytest
ruff check .
ruff format --check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development conventions.

## Disclaimer

This project is for educational and research purposes only. It is not investment advice. Market and economic data may be revised, delayed, incomplete, or subject to provider terms. Validate all data and methodology before relying on results.
