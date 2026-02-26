import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import EMNIST
from torchvision.transforms import v2 as T

print("START TRAINING")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Предобработка из подсказки: фиксированный поворот -90° и hflip для коррекции ориентации EMNIST
transforms = T.Compose([
    T.RandomRotation(degrees=(-90, -90)),  # Фиксированный поворот на -90° (по часовой на 90°)
    T.RandomHorizontalFlip(p=1),  # Всегда flip горизонтально
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(mean=[0.1751], std=[0.3332])  # Фикс: списки для 1 канала
])

# Загрузка датасета
train_dataset = EMNIST(root='./emnist', split='balanced', train=True, download=True, transform=transforms)
test_dataset = EMNIST(root='./emnist', split='balanced', train=False, download=True, transform=transforms)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128)

num_classes = len(train_dataset.classes)  # 47 классов

# =========================
# МОДЕЛЬ (с class embeddings из подсказки для кондиционирования, но для классификации упрощаем)
# =========================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# ОБУЧЕНИЕ
# =========================

EPOCHS = 20

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # ----- Валидация -----
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = outputs.argmax(1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.2f} | Accuracy: {accuracy:.2f}%")

# =========================
# СОХРАНЕНИЕ
# =========================

torch.save(model.state_dict(), "emnist_model.pth")
print("MODEL SAVED SUCCESSFULLY")
















# ДОП ВАРИАНТ=================

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from torchvision import datasets, transforms as T
# from torchvision.transforms import v2

# # ────────────────────────────────────────────────
# #          КОНФИГУРАЦИЯ (всё меняй здесь)
# # ────────────────────────────────────────────────

# CONFIG = {
#     # Пути и датасет
#     "root": "./emnist_data",
#     "split": "balanced",                # balanced / letters / digits / mnist
#     "download": True,

#     # Обучение
#     "batch_size": 128,
#     "epochs": 40,
#     "learning_rate": 0.001,
#     "device": "cuda" if torch.cuda.is_available() else "cpu",

#     # Аугментации и предобработка
#     "normalize_mean": [0.1751],
#     "normalize_std": [0.3332],
#     "rotation_fix": (-90, -90),         # фиксированный поворот для коррекции EMNIST
#     "horizontal_flip": True,            # всегда flip для коррекции ориентации

#     # Модель
#     "dropout_rate": 0.4,
#     "hidden_fc": 256,
#     "num_classes": None,                # будет определено автоматически

#     # Дополнительно
#     "save_path": "emnist_model.pth",
#     "print_every": 5                    # каждые N эпох показывать точность
# }

# print(f"START TRAINING | Device: {CONFIG['device']}")

# # ────────────────────────────────────────────────
# #          Трансформации
# # ────────────────────────────────────────────────

# train_transforms = v2.Compose([
#     # Фиксированная коррекция ориентации EMNIST (самое важное!)
#     v2.RandomRotation(degrees=CONFIG["rotation_fix"]),
#     v2.RandomHorizontalFlip(p=1.0 if CONFIG["horizontal_flip"] else 0.0),

#     # Аугментации (можно включать/выключать)
#     # v2.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.92, 1.08)),
#     # v2.ColorJitter(brightness=0.1, contrast=0.1),

#     v2.ToImage(),
#     v2.ToDtype(torch.float32, scale=True),
#     v2.Normalize(mean=CONFIG["normalize_mean"], std=CONFIG["normalize_std"])
# ])

# test_transforms = v2.Compose([
#     v2.RandomRotation(degrees=CONFIG["rotation_fix"]),
#     v2.RandomHorizontalFlip(p=1.0 if CONFIG["horizontal_flip"] else 0.0),
#     v2.ToImage(),
#     v2.ToDtype(torch.float32, scale=True),
#     v2.Normalize(mean=CONFIG["normalize_mean"], std=CONFIG["normalize_std"])
# ])

# # ────────────────────────────────────────────────
# #          Датасеты и лоадеры
# # ────────────────────────────────────────────────

# train_dataset = datasets.EMNIST(
#     root=CONFIG["root"],
#     split=CONFIG["split"],
#     train=True,
#     download=CONFIG["download"],
#     transform=train_transforms
# )

# test_dataset = datasets.EMNIST(
#     root=CONFIG["root"],
#     split=CONFIG["split"],
#     train=False,
#     download=CONFIG["download"],
#     transform=test_transforms
# )

# CONFIG["num_classes"] = len(train_dataset.classes)
# print(f"Classes: {CONFIG['num_classes']} | Examples: {len(train_dataset)} train / {len(test_dataset)} test")

# train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
# test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"], shuffle=False)

# # ────────────────────────────────────────────────
# #          Модель
# # ────────────────────────────────────────────────

# class EMNIST_CNN(nn.Module):
#     def __init__(self, num_classes):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(1, 32, 3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(),
#             nn.MaxPool2d(2),

#             nn.Conv2d(32, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.MaxPool2d(2),

#             # Можно добавить третий слой, если точность низкая
#             # nn.Conv2d(64, 128, 3, padding=1),
#             # nn.BatchNorm2d(128),
#             # nn.ReLU(),
#             # nn.MaxPool2d(2),
#         )

#         self.fc = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(64 * 7 * 7, CONFIG["hidden_fc"]),
#             nn.ReLU(),
#             nn.Dropout(CONFIG["dropout_rate"]),
#             nn.Linear(CONFIG["hidden_fc"], num_classes)
#         )

#     def forward(self, x):
#         x = self.conv(x)
#         x = self.fc(x)
#         return x

# model = EMNIST_CNN(CONFIG["num_classes"]).to(CONFIG["device"])

# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

# # ────────────────────────────────────────────────
# #          Обучение
# # ────────────────────────────────────────────────

# for epoch in range(CONFIG["epochs"]):
#     model.train()
#     running_loss = 0.0

#     for images, labels in train_loader:
#         images, labels = images.to(CONFIG["device"]), labels.to(CONFIG["device"])

#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()

#         running_loss += loss.item()

#     # Валидация каждые print_every эпох
#     if (epoch + 1) % CONFIG["print_every"] == 0 or epoch == CONFIG["epochs"] - 1:
#         model.eval()
#         correct, total = 0, 0
#         val_loss = 0.0

#         with torch.no_grad():
#             for images, labels in test_loader:
#                 images, labels = images.to(CONFIG["device"]), labels.to(CONFIG["device"])
#                 outputs = model(images)
#                 loss = criterion(outputs, labels)
#                 val_loss += loss.item()

#                 _, predicted = torch.max(outputs, 1)
#                 total += labels.size(0)
#                 correct += (predicted == labels).sum().item()

#         accuracy = 100 * correct / total
#         print(f"Epoch {epoch+1:3d}/{CONFIG['epochs']} | "
#               f"Train Loss: {running_loss/len(train_loader):.4f} | "
#               f"Val Loss: {val_loss/len(test_loader):.4f} | "
#               f"Accuracy: {accuracy:.2f}%")

# # Сохранение
# torch.save(model.state_dict(), CONFIG["save_path"])
# print(f"Модель сохранена: {CONFIG['save_path']}")