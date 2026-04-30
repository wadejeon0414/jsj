# AGENTS.md - Web Version

This file provides guidelines for agentic coding agents operating in the web version of the handwritten digit recognition project.

## Project Overview

This is the web version of the handwritten digit recognition program using CNN with PyTorch (MNIST dataset). It provides a web interface for digit recognition.

## Directory Structure
```
web_version/
├── main.py              # Entry point
├── handwriting_recognition.py  # Main module with CNN model
├── pyproject.toml       # Project configuration
├── .python-version      # Python version (3.12)
├── digit_model.pth      # Trained model weights
├── .gitignore
└── data/                # MNIST dataset storage
```

## Build/Lint/Test Commands

### Python Version
- Python 3.12 required

### Running the Project
```bash
# Default: train the model
python handwriting_recognition.py

# Run web server (to be implemented)
python main.py

# Predict from image file
python handwriting_recognition.py --predict <image_path>
```

### Linting
```bash
ruff check .
ruff check --fix .
```

### Testing
```bash
pytest
pytest tests/test_file.py
pytest tests/test_file.py::test_function_name
```

## Code Style Guidelines

### Imports
- Standard library first, then third-party, then local
- Group: `import X`, `from X import Y`

### Formatting
- PEP 8, line length 88
- Use `ruff format .`

### Types
- Use type hints: `def foo(x: int) -> str:`
- Use `typing` for complex types

### Naming
- Variables/functions: `snake_case`
- Classes: `PascalCase`
- Constants: `UPPER_SNAKE_CASE`
- Files: `snake_case.py`

### Error Handling
- Use specific exceptions, log or re-raise with context

### Docstrings
- Google-style: Args, Returns, Raises sections

### PyTorch Conventions
- Use `torch.device` for device management
- `model.eval()` before inference, `model.train()` before training
- Use `torch.no_grad()` for inference

### Web Framework Considerations
- Use lightweight web framework (Flask/FastAPI recommended)
- Return predictions as JSON
- Handle CORS if needed for frontend integration

### Dependencies (pyproject.toml)
```toml
[project]
dependencies = [
    "torch>=2.0.0",
    "numpy>=1.24.0",
    "flask>=2.0.0",  # or fastapi
    "pillow>=9.0.0",
]
```

### Git
- Never commit `.pth` model files or data
- Use `.gitignore`
- Conventional commits: `feat:`, `fix:`, `refactor:`

### Lint Before Commit
```bash
ruff check . && ruff format .
```

## Web API Design

### Endpoints (Suggested)
- `POST /predict` - Receive image, return prediction
- `GET /health` - Health check
- `GET /model/info` - Model information