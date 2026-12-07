"""ЛР №6. Журавлёв Данил, ИВТИИбд-33. Классификация одежды."""
from pathlib import Path
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from check_model import names, report

folder = Path(__file__).resolve().parent
keras.utils.set_random_seed(7)

import gzip
import struct
from urllib.request import urlopen


def read(name, shape):
    url = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/" + name + ".gz"
    print("Загрузка", name)
    with urlopen(url, timeout=120) as response:
        raw = gzip.decompress(response.read())
    size = 4 * (len(shape) + 1)
    header = struct.unpack(">" + "I" * (len(shape) + 1), raw[:size])
    if header != (2048 + len(shape), *shape):
        raise ValueError("Неверный заголовок файла " + name)
    return np.frombuffer(raw, dtype=np.uint8, offset=size).reshape(shape)

def load_backup():
    return ((read("train-images-idx3-ubyte", (60000, 28, 28)),
             read("train-labels-idx1-ubyte", (60000,))),
            (read("t10k-images-idx3-ubyte", (10000, 28, 28)),
             read("t10k-labels-idx1-ubyte", (10000,))))

try:
    (x, y), (test, labels) = keras.datasets.fashion_mnist.load_data()
except Exception as error:
    print("Используется резервный источник.", error)
    (x, y), (test, labels) = load_backup()
np.savez_compressed(folder / "test.npz", test=test, labels=labels)

# Перемешиваем только обучающую часть. Последние 6000 примеров пойдут на валидацию.
order = np.random.default_rng(7).permutation(len(x))
x, y = x[order, ..., None], y[order]
print("Обучение 54000, валидация 6000, тест", len(test))

# Нормализация входит в модель и одинаково применяется при обучении и проверке.
model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Rescaling(1 / 255),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.35),
    layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()
path = folder / "fashion.keras"
h = model.fit(x, y, validation_split=0.1, epochs=15, batch_size=128, verbose=2,
              callbacks=[
                  keras.callbacks.ModelCheckpoint(str(path), save_best_only=True, monitor="val_loss"),
                  keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=4)
              ]).history

best = int(np.argmin(h["val_loss"])) + 1
epochs = range(1, len(h["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, title in zip(axes, ["loss", "accuracy"], ["Функция потерь", "Доля верных ответов"]):
    ax.plot(epochs, h[key], label="Обучение")
    ax.plot(epochs, h["val_" + key], label="Валидация")
    ax.axvline(best, color="gray", linestyle=":", label="Сохранённая эпоха")
    ax.set(title=title, xlabel="Эпоха")
    ax.legend()
fig.tight_layout()
fig.savefig(folder / "training_curves.png", dpi=150)
plt.close(fig)

# Итоговую точность измеряем по сохранённой модели на отдельном тесте.
saved = keras.models.load_model(path, compile=False)
pred = saved.predict(test[..., None], verbose=0).argmax(axis=1)
summary, cm = report(labels, pred)
result = f"Fashion-MNIST. Лучшая эпоха {best} из {len(epochs)}.\n" + summary
print(result)
(folder / "result.txt").write_text(result, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(cm, cmap="Blues")
ax.set(xticks=range(10), yticks=range(10), xlabel="Прогноз сети",
       ylabel="Правильный класс", title="Матрица ошибок на тестовой выборке")
ax.set_xticklabels(names, rotation=40, ha="right")
ax.set_yticklabels(names)
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i,j], ha="center", va="center",
                color="white" if cm[i,j] > cm.max()/2 else "black")
fig.tight_layout()
fig.savefig(folder / "confusion_matrix.png", dpi=150)
print("Готово. Для проверки запустите check_model.py")
