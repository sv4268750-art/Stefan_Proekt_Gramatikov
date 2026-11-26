"""Учебна прогноза за успеха на рекламна кампания."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

CHANNELS = {"email": "имейл", "social": "социални мрежи", "search": "търсачка"}


def features(discount, audience_fit, channel):
    return {"discount": discount / 100, "audience_fit": audience_fit / 100, "channel": channel}


def train():
    with Path(__file__).with_name("data.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    inputs = [features(int(row["discount"]), int(row["audience_fit"]), row["channel"])
              for row in rows]
    outcomes = [int(row["success"]) for row in rows]
    x_train, x_test, y_train, y_test = train_test_split(
        inputs, outcomes, test_size=0.2, random_state=42, stratify=outcomes
    )
    model = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    return model, x_test, y_train, y_test


def evaluate(model, x_test, y_train, y_test):
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    majority = Counter(y_train).most_common(1)[0][0]
    baseline = y_test.count(majority)
    mistake = next(
        ((example, actual, predicted)
         for example, actual, predicted in zip(x_test, y_test, predictions)
         if actual != predicted),
        None,
    )
    return matrix, baseline, mistake


def describe_mistake(mistake):
    example, actual, predicted = mistake
    return (f"{example['discount']:.0%} отстъпка, аудитория "
            f"{example['audience_fit']:.0%} съвпадение и канал "
            f"{CHANNELS[example['channel']]}. Записан клас: {actual}. Прогноза: {predicted}.")


def main():
    parser = argparse.ArgumentParser(description="Прогноза за успех на кампания")
    parser.add_argument("--discount", type=int, default=25, help="Отстъпка от 0 до 50")
    parser.add_argument("--fit", type=int, default=80, help="Оценка от 0 до 100")
    parser.add_argument("--channel", choices=CHANNELS, default="email")
    args = parser.parse_args()
    if not 0 <= args.discount <= 50 or not 0 <= args.fit <= 100:
        parser.error("Отстъпката трябва да е 0–50, а оценката на аудиторията 0–100.")

    model, x_test, y_train, y_test = train()
    matrix, baseline, mistake = evaluate(model, x_test, y_train, y_test)
    correct = matrix.trace()
    print(f"Точност: {correct}/{len(y_test)} ({correct / len(y_test):.1%})")
    print(f"Най-чест клас като базово сравнение: {baseline}/{len(y_test)}")
    print("Матрица (ред: записан клас, колона: прогноза; класове 0 и 1):")
    print(matrix)
    if mistake:
        print("Пример за грешка: " + describe_mistake(mistake))
    probability = model.predict_proba([features(args.discount, args.fit, args.channel)])[0, 1]
    print(f"Вероятност за успех: {probability:.1%}")
    print("Прогноза:", "успех" if probability >= 0.5 else "неуспех")


if __name__ == "__main__":
    main()
