# import torch
# import torch.nn as nn
# from flask import Flask, render_template, request, jsonify
# from PIL import Image
# import io
# import base64
# import numpy as np

# app = Flask(__name__)

# # ===== Модель CNN (та же, что в обучении) =====
# class CNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(1, 32, 3, padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(2),

#             nn.Conv2d(32, 64, 3, padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(2)
#         )

#         self.fc = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(64 * 7 * 7, 128),
#             nn.ReLU(),
#             nn.Linear(128, 10)
#         )

#     def forward(self, x):
#         return self.fc(self.conv(x))


# device = torch.device("cpu")
# model = CNN().to(device)
# model.load_state_dict(torch.load("model.pth", map_location=device))
# model.eval()


# # ===== Предобработка изображения =====
# def preprocess(img):
#     img = img.convert("L")        # grayscale
#     img = img.resize((28, 28))    # размер MNIST
#     img = np.array(img)

#     img = 255 - img               # инверсия (фон чёрный)
#     img = img / 255.0             # нормализация

#     img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
#     return img


# # ===== Главная страница =====
# @app.route("/")
# def index():
#     return render_template("index.html")


# # ===== Распознавание с canvas =====
# @app.route("/predict_canvas", methods=["POST"])
# def predict_canvas():
#     data = request.json["image"]

#     # убираем префикс base64
#     img_str = data.split(",")[1]
#     img_bytes = base64.b64decode(img_str)

#     img = Image.open(io.BytesIO(img_bytes))
#     img = preprocess(img)

#     with torch.no_grad():
#         output = model(img)
#         prob = torch.softmax(output, dim=1)
#         pred = torch.argmax(prob).item()
#         confidence = prob[0][pred].item()

#     return jsonify({"digit": pred, "confidence": round(confidence * 100, 2)})


# # ===== Распознавание загруженного файла =====
# @app.route("/predict_upload", methods=["POST"])
# def predict_upload():
#     file = request.files["file"]
#     img = Image.open(file.stream)
#     img = preprocess(img)

#     with torch.no_grad():
#         output = model(img)
#         prob = torch.softmax(output, dim=1)
#         pred = torch.argmax(prob).item()
#         confidence = prob[0][pred].item()

#     return jsonify({"digit": pred, "confidence": round(confidence * 100, 2)})


# if __name__ == "__main__":
#     app.run(debug=True)





import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64
import numpy as np

app = Flask(__name__)

# =========================
# МОДЕЛЬ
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
            nn.Linear(256, 47)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# =========================
# ЗАГРУЗКА МОДЕЛИ
# =========================

device = torch.device("cpu")
model = CNN().to(device)
model.load_state_dict(torch.load("emnist_model.pth", map_location=device))
model.eval()


# =========================
# КЛАССЫ EMNIST BALANCED
# =========================

EMNIST_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"


# =========================
# ПРЕДОБРАБОТКА (на основе подсказки: бинаризация, центрирование, нормализация; без rot/flip)
# =========================

def preprocess(img):
    # 1. Переводим в grayscale
    img = img.convert("L")
    img = np.array(img)

    # 2. ИНВЕРСИЯ ЦВЕТА (Черное становится белым, а белое - черным)
    # Это самое важное! Теперь фон = 0, а рисунок = 255.
    img = 255 - img

    # 3. Бинаризация (убираем полутона от сглаживания кисти)
    img = (img > 128) * 255

    # 4. Поиск границ символа (теперь img > 0 найдет именно сам рисунок)
    coords = np.column_stack(np.where(img > 0))
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        img = img[y0:y1+1, x0:x1+1]

    # 5. Делаем квадрат с отступами (Padding)
    # В EMNIST символы не касаются краев, у них есть отступы.
    h, w = img.shape
    size = max(h, w)
    
    # Добавляем 15% отступа, чтобы символ был по центру 28x28
    pad = int(size * 0.15) 
    new_size = size + pad * 2
    
    square = np.zeros((new_size, new_size), dtype=np.uint8)
    y_off = pad + (size - h) // 2
    x_off = pad + (size - w) // 2
    
    # Вставляем вырезанный символ в центр черного квадрата
    square[y_off:y_off+h, x_off:x_off+w] = img

    # 6. Resize -> 28x28 (используем качественное сжатие)
    img = Image.fromarray(square).resize((28, 28), Image.Resampling.LANCZOS)
    
    # 7. Переводим в формат для нейросети
    img = np.array(img) / 255.0

    # 8. Нормализация (как при обучении)
    mean = 0.1751
    std = 0.3332
    img = (img - mean) / std

    # Превращаем в тензор [1, 1, 28, 28]
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    return img

# =========================
# ГЛАВНАЯ СТРАНИЦА
# =========================

@app.route("/")
def index():
    return render_template("index.html")


# =========================
# PREDICT CANVAS
# =========================

@app.route("/predict_canvas", methods=["POST"])
def predict_canvas():
    data = request.json["image"]

    img_str = data.split(",")[1]
    img_bytes = base64.b64decode(img_str)

    img = Image.open(io.BytesIO(img_bytes))
    img = preprocess(img)

    with torch.no_grad():
        output = model(img)
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob).item()
        confidence = prob[0][pred].item()

    symbol = EMNIST_CLASSES[pred]

    return jsonify({
        "symbol": symbol,
        "confidence": round(confidence * 100, 2)
    })


# =========================
# PREDICT UPLOAD
# =========================

@app.route("/predict_upload", methods=["POST"])
def predict_upload():
    file = request.files["file"]

    img = Image.open(file.stream)
    img = preprocess(img)

    with torch.no_grad():
        output = model(img)
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob).item()
        confidence = prob[0][pred].item()

    symbol = EMNIST_CLASSES[pred]

    return jsonify({
        "symbol": symbol,
        "confidence": round(confidence * 100, 2)
    })


# =========================
# ЗАПУСК
# =========================

if __name__ == "__main__":
    app.run(debug=True)