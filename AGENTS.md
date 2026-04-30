# AGENTS.md

This file provides guidelines for agentic coding agents operating in this repository.

## Project Overview

This is a Python project for handwritten digit recognition using CNN with PyTorch (MNIST dataset). Located in `/home/pz1004/JSJ/OCR`.

## Build/Lint/Test Commands

### Python Version
- Python 3.12 required (see `.python-version`)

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
# Run ruff linter (if installed)
ruff check .

# Run ruff with auto-fix
ruff check --fix .
```

### Testing
No tests currently exist. When tests are added:
```bash
# Run all tests
pytest

# Run a single test file
pytest tests/test_file.py

# Run a specific test
pytest tests/test_file.py::test_function_name
```

## Code Style Guidelines

### Imports
- Standard library imports first, then third-party, then local
- Group imports by type: `import X`, `from X import Y`
- Use absolute imports for package modules

### Formatting
- Follow PEP 8 style guide
- Line length: 88 characters (Black default)
- Use Black for formatting: `black .`
- Enable Ruff formatter as alternative: `ruff format .`

### Types
- Use type hints for all function signatures
- Use `typing` module for complex types (List, Dict, Optional, Union)
- Example:
  ```python
  def process_data(data: list[int], config: dict[str, Any]) -> tuple[int, str]:
  ```

### Naming Conventions
- Variables: `snake_case` (e.g., `batch_size`, `learning_rate`)
- Functions: `snake_case` (e.g., `train_model`, `get_data_loaders`)
- Classes: `PascalCase` (e.g., `CNN`, `HandwritingRecognizer`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_EPOCHS`, `DEFAULT_BATCH_SIZE`)
- Files: `snake_case.py`

### Error Handling
- Use specific exception types rather than bare `except`
- Always log or re-raise exceptions with context
- Example:
  ```python
  try:
      result = load_model(path)
  except FileNotFoundError as e:
      print(f"Model file not found: {path}")
      raise
  ```

### Docstrings
- Use Google-style or NumPy-style docstrings
- Include Args, Returns, Raises sections for functions
- Example:
  ```python
  def train_model(model, data_loader, epochs):
      """
      Trains the model on the provided data.
      
      Args:
          model: The neural network model to train.
          data_loader: DataLoader containing training data.
          epochs: Number of training epochs.
      
      Returns:
          Trained model instance.
      """
  ```

### PyTorch Conventions
- Use `torch.device` for device management
- Call `model.eval()` before inference, `model.train()` before training
- Use `torch.no_grad()` for inference
- Use `@torch.no_grad()` decorator for prediction functions

### Project Structure
```
OCR/
├── main.py              # Entry point
├── handwriting_recognition.py  # Main module
├── pyproject.toml       # Project configuration
├── .python-version      # Python version
├── digit_model.pth      # Trained model weights
└── data/                # Dataset storage
```

### Dependencies
Add dependencies to `pyproject.toml`:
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

### Git Conventions
- Never commit large model files (`.pth`) or data files to version control
- Add them to `.gitignore`
- Use conventional commit messages: `feat:`, `fix:`, `refactor:`, `test:`

### Lint Before Committing
Run linting and formatting before submitting changes:
```bash
ruff check . && ruff format .
```

## Common Tasks

### Adding a New Feature
1. Create feature branch: `git checkout -b feature/name`
2. Implement in appropriate module
3. Add tests if applicable
4. Run lint/format
5. Commit and push

### Running Single Test
```bash
pytest tests/path/to/test_file.py::TestClass::test_method
```

### Debugging
- Use `print()` statements or Python debugger (`pdb`)
- For PyTorch: check tensor shapes with `.shape`
- Verify device placement: `tensor.device`
