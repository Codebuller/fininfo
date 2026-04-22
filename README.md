# FinInfo

Crypto market-data and research sandbox for collecting, aggregating, and testing
quantitative strategies on Bybit/Binance data.

## Repository Layout

- `core/` - collectors, message bus, storage adapters, and shared models
- `jobs/` - aggregation and deployment flows
- `workers/` - Kafka consumers and QuestDB writers
- `scraper_scripts/` - news and market data collection scripts
- `portfolio_management/` - portfolio construction experiments
- `ds/` - research notebooks and feature-generation scripts
- `config/` - application settings and monitoring config

## Notes

- Large raw datasets, notebook checkpoints, and local environment files are
  intentionally excluded from git.
- The repo is meant to show the codebase structure; local research inputs are
  expected to be supplied separately.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
python main.py
```

## Docker

The project also includes a root `docker-compose.yml` and `Dockerfile` for local
service orchestration.
