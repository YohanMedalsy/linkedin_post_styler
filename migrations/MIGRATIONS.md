# Database Migrations with Alembic

This project uses Alembic for database schema migrations. Alembic is a database migration tool for SQLAlchemy that helps manage database schema changes in a version-controlled way.

## What We've Set Up

1. **Alembic Configuration**: `alembic.ini` - Contains database connection and migration settings
2. **Migration Environment**: `migrations/env.py` - Connects Alembic to our SQLAlchemy models
3. **Migration Scripts**: `migrations/versions/` - Contains individual migration files
4. **Helper Script**: `run_migrations.sh` - Script to run migrations using `DATABASE_URL`

## How to Use

### 1. Run migrations

Set `DATABASE_URL` and run the helper script:

```bash
export DATABASE_URL='postgresql://USER:PASSWORD@HOST:PORT/DBNAME'
./run_migrations.sh
```

### 2. Creating New Migrations

When you need to make database schema changes:

```bash
# Create a new migration
alembic revision --autogenerate -m "Description of changes"

# Or create an empty migration
alembic revision -m "Description of changes"
```

### 3. Running Migrations

```bash
# Apply all pending migrations
alembic upgrade head

# Apply specific migration
alembic upgrade <revision_id>

# Rollback one migration
alembic downgrade -1

# Rollback to specific migration
alembic downgrade <revision_id>
```

### 4. Checking Migration Status

```bash
# Show current migration status
alembic current

# Show migration history
alembic history

# Show pending migrations
alembic show <revision_id>
```

## Migration File Structure

Each migration file contains:

- **upgrade()**: Code to apply the migration
- **downgrade()**: Code to rollback the migration
- **revision**: Unique identifier for the migration
- **down_revision**: Points to the previous migration

## Best Practices

1. **Always test migrations** on a development database first
2. **Keep migrations small and focused** - one logical change per migration
3. **Use descriptive migration names** that explain what the change does
4. **Never edit existing migrations** that have been applied to production
5. **Always include a downgrade function** for rollback capability

## Troubleshooting

### Common Issues

1. **Connection refused**: Database is not running or wrong connection string
2. **Column already exists**: Migration tries to add a column that already exists
3. **Missing dependencies**: Install required packages (psycopg2-binary, asyncpg)

## Next Steps

You can:

1. **Set up a migration workflow** for your team
2. **Automate migrations** in your deployment pipeline
3. **Create more migrations** as your schema evolves
4. **Set up migration testing** in your CI/CD pipeline

## Files Created

- `alembic.ini` - Alembic configuration
- `migrations/env.py` - Migration environment
- `migrations/script.py.mako` - Migration template
- `migrations/versions/a6b61d982d04_add_missing_columns_to_voice_profile.py` - First migration
- `run_migrations.sh` - Helper script for Docker environments
- `src/db.py` - Separated database engine configuration
