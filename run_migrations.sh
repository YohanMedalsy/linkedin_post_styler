#!/bin/bash

set -euo pipefail

if [ -z "${DATABASE_URL:-}" ]; then
  echo "ERROR: DATABASE_URL is not set."
  echo "Example: export DATABASE_URL='postgresql://USER:PASSWORD@HOST:PORT/DBNAME'"
  exit 1
fi

echo "Running Alembic migrations..."
alembic upgrade head

echo "Migrations completed successfully."
