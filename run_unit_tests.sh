#!/bin/bash
set -e

VENV_DIR=".test-venv"

# Create venv
python3 -m venv $VENV_DIR
source $VENV_DIR/bin/activate

# Install requirements
pip install -r requirements-dev.txt

# Run tests with correct PYTHONPATH
PYTHONPATH=. pytest test

# Deactivate and remove venv
deactivate
rm -rf $VENV_DIR 