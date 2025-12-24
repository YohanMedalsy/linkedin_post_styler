# LinkedIn Post Styler API

FastAPI service for restyling LinkedIn posts to match a user's voice with safety and quality checks.

## Features
- Voice profile management and updates
- Post restyling pipeline with validation
- Preservation, safety, and compliance checks
- Optional semantic retrieval for style examples

## API endpoints
- `GET /api/health` - Health check endpoint (no authentication required)
- `POST /api/process-posts` - Run the agent pipeline on given advocate's posts
- `GET /api/restyled-posts` - Get restyled posts for an advocate
- `POST /api/restyle` - Restyle posts
- `POST /api/voice` - Initialize advocate's voice profile
- `PUT /api/voice` - Update advocate's voice profile
- `POST /api/voice/learn` - Learn from published posts to refine the voice profile

## Config setup
1. Copy `.env.example` to `.env`.
2. Fill in `API_KEY`, `DATABASE_URL`, and any LLM provider keys you plan to use.
3. Run migrations with `./run_migrations.sh`.

## Development setup
```bash
pip install -r requirements-dev.txt
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

## Production setup
```bash
pip install -r requirements-prod.txt
# Example Gunicorn command
gunicorn -k uvicorn.workers.UvicornWorker src.main:app --bind 0.0.0.0:8000
```

## Tests
```bash
./run_unit_tests.sh
```
