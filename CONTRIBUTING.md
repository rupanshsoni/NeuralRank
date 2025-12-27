# Contributing to NeuralRank

Thanks for considering a contribution! Here's how to get started.

## Development Setup

```bash
# Clone the repo
git clone <repo-url>
cd neuralrank

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Code Style

- Follow PEP 8 conventions.
- Add docstrings to all public classes and functions.
- Keep functions focused — one responsibility per function.

## Pull Request Process

1. Fork the repository and create a feature branch.
2. Make your changes with clear, descriptive commits.
3. Ensure all existing tests pass and add new tests for new functionality.
4. Open a pull request with a summary of the changes.

## Reporting Issues

Open a GitHub issue with:
- A clear title and description.
- Steps to reproduce (if it's a bug).
- Expected vs. actual behaviour.
