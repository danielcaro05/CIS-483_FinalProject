import torch
import torch.nn as nn
import torch.optim as optim
from model import get_model
from dataset import get_data_loaders
from time import time
import torchvision.transforms as transforms



start_time = time()

data_dir = r"Data/Images/Images"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Apply light augmentation during training so the model sees slightly varied
# versions of the same images and generalizes better.
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    # Normalization parameters match the ImageNet Standard
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# `get_data_loaders` returns the train/validation/test splits along with the
# discovered class metadata from the dataset directory.
train_loader, val_loader, test_loader, class_names, num_classes = get_data_loaders(data_dir, external_train_transform=train_transforms)
model = get_model(num_classes).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.0001)

num_epochs = 15

for epoch in range(num_epochs):
    # Training mode enables behaviors like gradient updates and any train-time
    # layers such as dropout/batch norm statistics updates.
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Backpropagation computes gradients, then the optimizer applies one
        # parameter update step.
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss:.4f}, Train Acc: {train_acc:.2f}%")

    # Evaluation mode disables train-time behavior so validation metrics are
    # measured consistently.
    model.eval()
    val_correct = 0
    val_total = 0

    # Validation does not need gradients, which saves memory and speeds things up.
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    val_acc = 100 * val_correct / val_total
    print(f"Val Acc: {val_acc:.2f}%")

# Save only the learned weights so they can be loaded into the same model architecture later.
torch.save(model.state_dict(), "model.pth")

# ---------------- TEST ACCURACY ----------------
model.eval()
test_correct = 0
test_total = 0

# Test accuracy is computed once at the end on data the model has not seen
# during training or validation.
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

test_acc = 100 * test_correct / test_total
print(f"Test Acc: {test_acc:.2f}%")

end_time = time()

print(f"{(end_time - start_time)/60} minutes")
