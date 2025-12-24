# Advocacy Agent AI Service

FastAPI service for restyling user's posts according to their tone of voice.

## API Endpoints

- `GET /api/health` - Health check endpoint (no authentication required)
- `POST /api/process-posts` - Run the agent pipeline on given advocate's posts
- `GET /api/restyled-posts` - Get restyled posts for an advocate
- `POST /api/restyle` - Restyle posts
- `POST /api/voice` - Initialize advocate's voice profile
- `PUT /api/voice` - Update advocate's voice profile
- `POST /api/voice/learn` - Learns from published posts to refine the soft constraints of a voice profile


## Features

### Core Functionality
- **Voice Profile Management**: Create and update personalized voice profiles
- **Post Restyling**: AI-powered post restyling using LangChain, Claude Sonnet 4.5, and OpenAI GPT-4o-mini
- **Validation**: Preservation, safety, and LinkedIn compliance checks

### AI Models
The service utilizes state-of-the-art models for different pipeline stages:
- **Restyling**: `claude-sonnet-4-5-20250929` (Claude Sonnet 4.5) for high-quality rewriting with extended thinking.
- **Tone Analysis**: `claude-haiku-4-5-20251001` (Claude Haiku 4.5) for fast and accurate style inference.
- **Judge/Evaluation**: `gpt-4o-mini` for cost-effective, multi-dimensional scoring and validation.
- **Content Safety**: OpenAI Moderation API + `roberta-hate-speech` (optional).


## Authentication

This API uses token-based authentication. All API endpoints (except the health check) require a valid API key to be provided in the `X-API-Key` header.

### How to use the API key

1. The API key is configured in the `.env` file with the `API_KEY` environment variable
2. For production, generate a strong random key and keep it secure
3. Include the API key in all requests with the `X-API-Key` header

Example request with an API key:

```bash
curl -X POST "http://advocacy-agent-service-url/run-cycle" \
     -H "X-API-Key: your-secure-api-key-here"
```

### Security Recommendations

1. Use a strong, randomly generated API key (at least 32 characters)
2. Rotate the API key periodically
3. Use HTTPS in production to encrypt API communications
4. Store the API key securely in client applications
5. Monitor and audit API usage

## Requirements Structure

This project uses a modular requirements structure to separate dependencies by environment:

- **`requirements-common.txt`**: Core dependencies needed in both development and production
- **`requirements-dev.txt`**: Development-specific dependencies (includes common + dev tools)
- **`requirements-prod.txt`**: Production-specific dependencies (includes common + production tools)

### Development Setup

For development with hot reload and debugging tools:

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run the API locally
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Setup

For production deployment:

```bash
# Install production dependencies
pip install -r requirements-prod.txt
# Example Gunicorn command
gunicorn -k uvicorn.workers.UvicornWorker src.main:app --bind 0.0.0.0:8000
```
