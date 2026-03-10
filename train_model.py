import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

csv_file = "dataset.csv"

if not os.path.exists(csv_file):
    print(f"Ошибка: Файл {csv_file} не найден!")
else:
    print("Загрузка данных...")
    df = pd.read_csv(csv_file, header=None)
    
    # --- ЭТА СТРОКА УДАЛИТ NaN (ПУСТЫЕ СТРОКИ) ---
    df = df.dropna()
    # ---------------------------------------------
    
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].astype(str) # Принудительно в текст
    
    print(f"Очищено данных. Осталось строк: {len(df)}")
    print(f"Жесты после чистки: {y.unique()}")

    print("Обучение модели...")
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X, y)

    joblib.dump(clf, "sign_model.pkl")
    print("Успешно! Теперь можно запускать main.py")
