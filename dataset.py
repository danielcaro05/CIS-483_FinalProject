import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


class SoccerPlayerDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.classes = []
        self.class_to_idx = {}

        self._build_dataset()

    def _build_dataset(self):
        player_folders = []

        for current_root, dirs, files in os.walk(self.root_dir):
            image_files = [
                f for f in files
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            if len(image_files) > 0:
                player_name = os.path.basename(current_root)
                player_folders.append((player_name, current_root, image_files))

        # unique player names
        self.classes = sorted(list(set([p[0] for p in player_folders])))
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        for player_name, folder_path, image_files in player_folders:
            label = self.class_to_idx[player_name]
            for img_file in image_files:
                img_path = os.path.join(folder_path, img_file)
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(data_dir, batch_size=32, img_size=224, external_train_transform=None):
    # 1. Use the external transform if provided, otherwise use this internal baseline
    train_transform = external_train_transform or transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Validation and Test MUST use the same Normalize and Resize as Training
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)), 
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Initialize the base dataset
    full_dataset = SoccerPlayerDataset(data_dir, transform=None)

    # 4. Split the dataset
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    # Use a generator for reproducible splits if you want, or just random
    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size]
    )

    # 5. Wrapper class (Keep this as you had it, it's correct for preventing leakage)
    class ApplyTransform(Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
            
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
            
        def __len__(self):
            return len(self.subset)

    # 6. Wrap and return loaders
    train_data = ApplyTransform(train_subset, transform=train_transform)
    val_data = ApplyTransform(val_subset, transform=val_transform)
    test_data = ApplyTransform(test_subset, transform=val_transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, full_dataset.classes, len(full_dataset.classes)