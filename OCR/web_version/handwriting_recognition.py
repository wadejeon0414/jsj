"""
Handwritten Digit Recognition using CNN with PyTorch
This module provides functionality to recognize handwritten digits (0-9)
using a Convolutional Neural Network trained on the MNIST dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


class CNN(nn.Module):
    """
    Convolutional Neural Network for digit classification.
    Architecture: Conv -> Pool -> Conv -> Pool -> Flatten -> Dense -> Output
    """

    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def get_data_loaders(batch_size: int = 64):
    """
    Creates and returns data loaders for MNIST dataset.

    Args:
        batch_size: Number of samples per batch

    Returns:
        Tuple of (train_loader, test_loader)
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epochs: int = 5,
) -> None:
    """
    Trains the CNN model on the MNIST dataset.

    Args:
        model: The CNN model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer for gradient descent
        device: Device to train on (cpu or cuda)
        epochs: Number of training epochs
    """
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        accuracy = 100.0 * correct / total
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")


def evaluate_model(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> float:
    """
    Evaluates the model on the test set.

    Args:
        model: The trained CNN model
        test_loader: DataLoader for test data
        device: Device to evaluate on

    Returns:
        Test accuracy as percentage
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


def predict_digit(
    model: nn.Module, image_tensor: torch.Tensor, device: torch.device
) -> int:
    """
    Predicts the digit from a single image tensor.

    Args:
        model: The trained CNN model
        image_tensor: Image tensor of shape (1, 1, 28, 28)
        device: Device to run prediction on

    Returns:
        Predicted digit (0-9)
    """
    model.eval()
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = output.max(1)
    return predicted.item()


def save_model(model: nn.Module, path: str) -> None:
    """
    Saves the model state dictionary to a file.

    Args:
        model: The CNN model to save
        path: Path to save the model
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model: nn.Module, path: str, device: torch.device) -> nn.Module:
    """
    Loads a saved model from file.

    Args:
        model: The CNN model instance
        path: Path to the saved model
        device: Device to load the model on

    Returns:
        Loaded model
    """
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def visualize_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_samples: int = 10,
) -> None:
    """
    Visualizes model predictions on test samples.

    Args:
        model: The trained CNN model
        test_loader: DataLoader for test data
        device: Device to run visualization on
        num_samples: Number of samples to display
    """
    model.eval()
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()

    with torch.no_grad():
        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            output = model(data.to(device))
            _, predicted = output.max(1)

            img = data[0].squeeze().cpu().numpy()
            axes[i].imshow(img, cmap="gray")
            axes[i].set_title(f"Pred: {predicted[0].item()}, True: {target[0].item()}")
            axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("predictions.png")
    plt.show()
    print("Visualization saved to predictions.png")


def main():
    """
    Main function to train and evaluate the digit recognition model.
    """
    print("=" * 60)
    print("Handwritten Digit Recognition - MNIST CNN")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    batch_size = 64
    learning_rate = 0.001
    epochs = 5

    print("\nLoading MNIST dataset...")
    train_loader, test_loader = get_data_loaders(batch_size)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    print("\nInitializing model...")
    model = CNN().to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\nTraining model...")
    train_model(model, train_loader, criterion, optimizer, device, epochs)

    print("\nEvaluating model...")
    test_accuracy = evaluate_model(model, test_loader, device)
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    model_path = "digit_model.pth"
    save_model(model, model_path)

    print("\nVisualizing some predictions...")
    visualize_predictions(model, test_loader, device)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Final test accuracy: {test_accuracy:.2f}%")
    print("=" * 60)


def predict_from_image(image_path: str) -> int:
    """
    Loads an image file and predicts the digit.

    Args:
        image_path: Path to the image file (PNG, JPG, etc.)

    Returns:
        Predicted digit (0-9)
    """
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)

    if Path("digit_model.pth").exists():
        model.load_state_dict(torch.load("digit_model.pth", map_location=device))
    else:
        raise FileNotFoundError("Model not found! Run training first.")

    img = Image.open(image_path).convert("L")
    img = img.resize((28, 28))
    img_array = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)
    img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)

    return predict_digit(model, img_tensor, device)


def draw_and_predict_gui():
    """
    Opens a GUI window to draw a digit with mouse using Pygame.
    Automatically runs inference when drawing stops.
    """
    import pygame
    from PIL import Image

    pygame.init()
    screen = pygame.display.set_mode((320, 450))
    pygame.display.set_caption("Handwritten Digit Recognition")

    canvas_surface = pygame.Surface((280, 280))
    canvas_surface.fill((255, 255, 255))

    font = pygame.font.Font(None, 28)
    result_text = [""]
    drawing = False
    last_pos = None
    clock = pygame.time.Clock()
    model = None
    device = None

    if Path("digit_model.pth").exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CNN().to(device)
        model.load_state_dict(torch.load("digit_model.pth", map_location=device))
    else:
        print("Warning: digit_model.pth not found. Run training first.")

    running = True
    while running:
        screen.fill((240, 240, 240))

        label = font.render("Draw a digit (0-9) with mouse", True, (0, 0, 0))
        screen.blit(label, (20, 10))

        pygame.draw.rect(screen, (255, 255, 255), (20, 40, 280, 280))
        screen.blit(canvas_surface, (20, 40))

        if result_text[0]:
            result_surf = pygame.font.Font(None, 36).render(
                result_text[0], True, (0, 0, 255)
            )
            screen.blit(result_surf, (100, 330))

        clear_btn = pygame.Rect(20, 380, 80, 30)
        pygame.draw.rect(screen, (200, 200, 200), clear_btn)
        clear_text = font.render("Clear", True, (0, 0, 0))
        screen.blit(clear_text, (35, 385))

        quit_btn = pygame.Rect(220, 380, 80, 30)
        pygame.draw.rect(screen, (200, 200, 200), quit_btn)
        quit_text = font.render("Quit", True, (0, 0, 0))
        screen.blit(quit_text, (245, 385))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if clear_btn.collidepoint(event.pos):
                    canvas_surface.fill((255, 255, 255))
                    result_text[0] = ""
                elif quit_btn.collidepoint(event.pos):
                    running = False
                else:
                    drawing = True
                    last_pos = (event.pos[0] - 20, event.pos[1] - 40)

            elif event.type == pygame.MOUSEMOTION:
                if drawing:
                    pos = (event.pos[0] - 20, event.pos[1] - 40)
                    if 0 <= pos[0] <= 280 and 0 <= pos[1] <= 280:
                        pygame.draw.line(canvas_surface, (0, 0, 0), last_pos, pos, 20)
                        last_pos = pos

            elif event.type == pygame.MOUSEBUTTONUP:
                if drawing and model and device:
                    drawing = False
                    pygame.draw.line(
                        canvas_surface,
                        (0, 0, 0),
                        last_pos,
                        (event.pos[0] - 20, event.pos[1] - 40),
                        20,
                    )

                    img = Image.frombytes(
                        "L",
                        (280, 280),
                        pygame.surfarray.pixels2d(canvas_surface).T.tobytes(),
                    )
                    img = img.resize((28, 28))
                    img_array = np.array(img).astype(np.float32) / 255.0
                    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)
                    img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)

                    digit = predict_digit(model, img_tensor, device)
                    result_text[0] = f"Predicted: {digit}"

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "--gui":
            draw_and_predict_gui()
        elif sys.argv[1] == "--predict" and len(sys.argv) > 2:
            digit = predict_from_image(sys.argv[2])
            print(f"Predicted digit: {digit}")
        else:
            print("Usage:")
            print("  python handwriting_recognition.py           # Train model")
            print(
                "  python handwriting_recognition.py --gui     # Draw and predict (GUI)"
            )
            print("  python handwriting_recognition.py --predict <image_path>")
    else:
        main()
