# AGENTS.md - Local Version

This file provides guidelines for agentic coding agents operating in the local version of the handwritten digit recognition project.

## Project Overview

This is the local/desktop version of the handwritten digit recognition program using CNN with PyTorch (MNIST dataset). It includes a GUI for drawing digits with mouse.

## Directory Structure
```
local_version/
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
# Train the model (default)
python handwriting_recognition.py

# Run GUI for drawing digits
python handwriting_recognition.py --gui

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

### Dependencies (pyproject.toml)
```toml
[project]
dependencies = [
    "torch>=2.0.0",
    "numpy>=1.24.0",
    "matplotlib>=3.7.0",
    "pillow>=9.0.0",
    "pygame>=2.0.0",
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