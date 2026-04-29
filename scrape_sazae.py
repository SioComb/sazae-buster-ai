from __future__ import annotations

import csv
import re
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


BASE_URL = "http://park11.wakwak.com/~hkn/"
OUTPUT_PATH = Path("data/sazae_janken.csv")

TARGET_PAGES = [
    "result.htm",
    "bunseki0.htm",
    "bunseki1.htm",
    "bunseki2.htm",
    "bunseki3.htm",
    "bunseki4.htm",
    "bunseki5.htm",
    "bunseki6.htm",
    "bunseki7.htm",
    "bunseki8.htm",
    "bunseki9.htm",
    "bunseki10.htm",
    "special.htm",
    "renzoku.htm",
]


def fetch_html(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 sazae-buster-ai/0.1"},
        timeout=10,
    )
    response.raise_for_status()

    # サイトのHTMLが Shift_JIS 指定
    response.encoding = "shift_jis"

    return response.text


def normalize_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ")

    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)

    return text


def parse_date_hand(text: str, source_page: str) -> list[dict[str, str]]:
    pattern = re.compile(
        r"(?P<year>\d{4})\s*年\s*"
        r"(?P<month>\d{1,2})\s*月\s*"
        r"(?P<day>\d{1,2})\s*日"
        r".{0,50}?"
        r"(?P<hand>グー|チョキ|パー)"
    )

    records: list[dict[str, str]] = []

    for match in pattern.finditer(text):
        year = int(match.group("year"))
        month = int(match.group("month"))
        day = int(match.group("day"))
        hand = match.group("hand")

        records.append(
            {
                "date": f"{year:04}-{month:02}-{day:02}",
                "hand": hand,
                "source_page": source_page,
            }
        )

    return records


def remove_duplicates(records: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    unique_records: list[dict[str, str]] = []

    for record in records:
        key = (record["date"], record["hand"])

        if key in seen:
            continue

        seen.add(key)
        unique_records.append(record)

    return unique_records


def save_csv(records: list[dict[str, str]]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["date", "hand", "source_page"],
        )

        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    all_records: list[dict[str, str]] = []

    for page in TARGET_PAGES:
        url = urljoin(BASE_URL, page)

        print("=" * 80)
        print(f"取得中: {page}")
        print(url)

        try:
            html = fetch_html(url)
        except requests.RequestException as e:
            print(f"取得失敗: {e}")
            continue

        text = normalize_text(html)
        records = parse_date_hand(text, page)

        print(f"抽出件数: {len(records)}")

        all_records.extend(records)

    if not all_records:
        print("データを抽出できませんでした。")
        return

    unique_records = remove_duplicates(all_records)

    # 日付順に並び替え
    unique_records.sort(key=lambda x: x["date"])

    save_csv(unique_records)

    print()
    print("CSVを作成しました。")
    print(f"出力先: {OUTPUT_PATH}")
    print(f"件数: {len(unique_records)}件")
    print()

    print("先頭10件:")
    for record in unique_records[:10]:
        print(record)

    print()
    print("末尾10件:")
    for record in unique_records[-10:]:
        print(record)


if __name__ == "__main__":
    main()