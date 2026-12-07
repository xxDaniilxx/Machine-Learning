"""ЛР №6. Загрузка сохранённой сети и проверка классификации."""
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent
names = ["Футболка или топ", "Брюки", "Пуловер", "Платье", "Пальто",
         "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботильон"]

def report(y, pred):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    correct = int(np.trace(cm))
    lines = [f"Верно {correct} из {len(y)}. Ошибок {len(y)-correct}.",
             f"Точность {correct/len(y):.2%}", "", "Доля верных ответов по классам"]
    for i, row in enumerate(cm):
        if row.sum():
            lines.append(f"{i}  {names[i]}  {row[i]}/{row.sum()}  ({row[i]/row.sum():.2%})")
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    if errors.max():
        i, j = np.unravel_index(errors.argmax(), errors.shape)
        lines.append(f"Частая ошибка. Класс «{names[i]}» определён как «{names[j]}» {errors[i,j]} раз.")
    lines.extend(["", "Матрица ошибок. Строки — правильный класс, столбцы — прогноз (0–9).", str(cm)])
    return "\n".join(lines), cm

def prepare(path):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")
        gray = Image.alpha_composite(bg, rgba).convert("L")
    a = np.asarray(gray)
    if a.max() == a.min():
        raise ValueError("На изображении нет различимых деталей.")
    # Для фотографии со светлым фоном меняем полярность.
    if np.median(np.concatenate([a[0], a[-1], a[:,0], a[:,-1]])) > 127:
        gray = ImageOps.invert(gray)
    if gray.size != (28, 28):
        gray = ImageOps.pad(gray, (28, 28), color=0)
    return np.asarray(gray).reshape(1, 28, 28, 1)

def main():
    from tensorflow import keras
    path = folder / "fashion.keras"
    if not path.exists():
        raise SystemExit("Сначала запустите train_model.py")
    model = keras.models.load_model(path, compile=False)
    while True:
        print("\nEnter — проверить весь тест. 1 — выбрать картинку. 2 — сохранить примеры. q — выйти.")
        choice = input("Можно также вставить путь к изображению > ").strip().strip('"')
        if choice.lower() == "q":
            break
        try:
            if not choice:
                with np.load(folder / "test.npz") as data:
                    pred = model.predict(data["test"][..., None], verbose=0).argmax(axis=1)
                    print(report(data["labels"], pred)[0])
                continue
            if choice == "2":
                from PIL import Image
                examples = folder / "examples"
                examples.mkdir(exist_ok=True)
                with np.load(folder / "test.npz") as data:
                    x, y = data["test"], data["labels"]
                    for i, name in enumerate(names):
                        index = np.flatnonzero(y == i)[0]
                        Image.fromarray(x[index]).save(examples / f"{i}_{name}.png")
                print("Примеры сохранены в", examples)
                continue
            if choice == "1":
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                choice = filedialog.askopenfilename(initialdir=str(folder / "examples" if (folder / "examples").exists() else folder))
                root.destroy()
                if not choice:
                    continue
            p = Path(choice)
            image = prepare(p if p.exists() else folder / p)
            scores = model.predict(image, verbose=0)[0]
            print("Ответ сети —", names[scores.argmax()])
            for i in scores.argsort()[::-1][:3]:
                print(f"{names[i]}  {scores[i]:.2%}")
        except Exception as error:
            print("Ошибка проверки.", error)

if __name__ == "__main__":
    main()
