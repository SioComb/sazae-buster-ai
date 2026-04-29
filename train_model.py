# coding: utf-8
# train_model.py

from __future__ import annotations

import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier


TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")

WINDOW_SIZE = 3

HAND_TO_ID = {
    "グー": 0,
    "チョキ": 1,
    "パー": 2,
}

ID_TO_HAND = {
    0: "グー",
    1: "チョキ",
    2: "パー",
}


def read_records(csv_path: Path) -> list[dict[str, str]]:
    """CSVを読み込み、時系列順に並べて返す。"""
    records: list[dict[str, str]] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            records.append(row)

    if not records:
        raise ValueError(f"CSVが空です: {csv_path}")

    # seq列があるならseq順、なければdate順にする
    if "seq" in records[0] and records[0]["seq"]:
        records.sort(key=lambda x: int(x["seq"]))
    else:
        records.sort(key=lambda x: x["date"])

    return records


def extract_hands(records: list[dict[str, str]], csv_path: Path) -> list[str]:
    """レコード一覧から hand 列だけを取り出す。"""
    hands: list[str] = []

    for row in records:
        hand = row["hand"].strip()

        if hand not in HAND_TO_ID:
            raise ValueError(f"不正な手があります: {hand} in {csv_path}")

        hands.append(hand)

    return hands


def encode_hands(hands: list[str]) -> list[int]:
    """グー・チョキ・パーを 0,1,2 に変換する。"""
    return [HAND_TO_ID[hand] for hand in hands]


def make_dataset(
    encoded_hands: list[int],
    window_size: int = WINDOW_SIZE,
) -> tuple[list[list[int]], list[int]]:
    """
    直近N回の手から、次回の手を予測する学習データを作る。

    例：
    hands = [チョキ, グー, グー, パー]

    window_size=3 の場合：
    X = [[チョキ, グー, グー]]
    y = [パー]
    """
    X: list[list[int]] = []
    y: list[int] = []

    for i in range(window_size, len(encoded_hands)):
        recent_hands = encoded_hands[i - window_size:i]
        next_hand = encoded_hands[i]

        X.append(recent_hands)
        y.append(next_hand)

    return X, y


def make_test_dataset_with_history(
    train_hands: list[int],
    test_hands: list[int],
    window_size: int = WINDOW_SIZE,
) -> tuple[list[list[int]], list[int]]:
    """
    テストデータ用のX, yを作る。

    test.csv の最初の予測には、直前の train.csv の末尾データが必要。
    そのため、train末尾 + test をつなげてから、test部分だけを評価対象にする。
    """
    if len(train_hands) < window_size:
        raise ValueError("訓練データが少なすぎます。")

    history = train_hands[-window_size:] + test_hands

    X: list[list[int]] = []
    y: list[int] = []

    # history の先頭 window_size 件は「予測のための過去履歴」なので、
    # その次から test_hands の各手を予測する
    for i in range(window_size, len(history)):
        recent_hands = history[i - window_size:i]
        next_hand = history[i]

        X.append(recent_hands)
        y.append(next_hand)

    return X, y


def winning_hand(hand: str) -> str:
    """予測したサザエさんの手に勝つ手を返す。"""
    if hand == "グー":
        return "パー"
    if hand == "チョキ":
        return "グー"
    if hand == "パー":
        return "チョキ"

    raise ValueError(f"不正な手です: {hand}")


def print_hand_count(title: str, hands: list[str]) -> None:
    """手の出現数を表示する。"""
    print(title)
    print(f"件数: {len(hands)}")
    print(f"グー: {hands.count('グー')}")
    print(f"チョキ: {hands.count('チョキ')}")
    print(f"パー: {hands.count('パー')}")
    print()


def main() -> None:
    train_records = read_records(TRAIN_PATH)
    test_records = read_records(TEST_PATH)

    train_hands_text = extract_hands(train_records, TRAIN_PATH)
    test_hands_text = extract_hands(test_records, TEST_PATH)

    print("=== データ確認 ===")
    print_hand_count("訓練データ", train_hands_text)
    print_hand_count("テストデータ", test_hands_text)

    print("訓練データ 先頭5件:", train_hands_text[:5])
    print("訓練データ 末尾5件:", train_hands_text[-5:])
    print("テストデータ 先頭5件:", test_hands_text[:5])
    print("テストデータ 末尾5件:", test_hands_text[-5:])
    print()

    train_hands = encode_hands(train_hands_text)
    test_hands = encode_hands(test_hands_text)

    X_train, y_train = make_dataset(train_hands, window_size=WINDOW_SIZE)

    # テストデータは、train末尾3件を履歴として使って評価する
    X_test, y_test = make_test_dataset_with_history(
        train_hands=train_hands,
        test_hands=test_hands,
        window_size=WINDOW_SIZE,
    )

    print("=== 学習データ確認 ===")
    print(f"X_train件数: {len(X_train)}")
    print(f"y_train件数: {len(y_train)}")
    print(f"X_test件数: {len(X_test)}")
    print(f"y_test件数: {len(y_test)}")
    print()

    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("=== 評価結果 ===")
    print(f"正解率: {accuracy_score(y_test, y_pred):.3f}")
    print()

    print("分類レポート:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=["グー", "チョキ", "パー"],
            zero_division=0,
        )
    )

    print("混同行列:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))
    print()

    # 次回予測は、最新データまで使って学習し直す
    all_hands_text = train_hands_text + test_hands_text
    all_hands = encode_hands(all_hands_text)

    X_all, y_all = make_dataset(all_hands, window_size=WINDOW_SIZE)

    final_model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42,
    )
    final_model.fit(X_all, y_all)

    latest_3 = all_hands[-WINDOW_SIZE:]
    pred_id = final_model.predict([latest_3])[0]
    pred_hand = ID_TO_HAND[pred_id]

    print("=== 次回予測 ===")
    print("最新3回:", [ID_TO_HAND[x] for x in latest_3])
    print("サザエさんの次回の手予測:", pred_hand)
    print("こちらが出すべき手:", winning_hand(pred_hand))


if __name__ == "__main__":
    main()