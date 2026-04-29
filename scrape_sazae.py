# codeing: utf-8
# scrape_sazae.py

# サザエさんのジャンケンデータをCSVとして抽出するスクリプト

"""
※  2013年12月1日みたいな変則的な情報は取得できない
例:
12	1	(1回目)チョキ	(1回目)グー	(1回目)グー	引き分け
12	1	(2回目)チョキ	(2回目)グー	(2回目)チョキ	勝ち
"""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup


BASE_URL = "http://park11.wakwak.com/~hkn/"
START_YEAR = 1996
END_YEAR = datetime.now().year

OUTPUT_PATH = Path("data/sazae_janken.csv")


def fetch_html(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 sazae-buster-ai/0.1"},
        timeout=10,
    )
    response.raise_for_status()

    # サイトは Shift_JIS
    response.encoding = "shift_jis"

    return response.text


def normalize_text(text: str) -> str:
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def parse_year_page(html: str, year: int, source_url: str) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")

    records: list[dict[str, str]] = []
    event_no = 1

    for tr in soup.find_all("tr"):
        cells = [
            normalize_text(td.get_text(" "))
            for td in tr.find_all("td")
        ]

        if len(cells) < 6:
            continue

        if cells[0] == "月" and cells[1] == "日":
            continue

        month_text = cells[0]
        day_text = cells[1]

        # 「サザエさんが実際に出した手」は基本的に後ろから2番目
        sazae_hand = cells[-2]

        if not month_text.isdigit() or not day_text.isdigit():
            continue

        if sazae_hand not in {"グー", "チョキ", "パー"}:
            continue

        month = int(month_text)
        day = int(day_text)

        records.append(
            {
                "date": f"{year:04}-{month:02}-{day:02}",
                "event_no": str(event_no),
                "hand": sazae_hand,
                "source_url": source_url,
            }
        )

        event_no += 1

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
            fieldnames=["date", "hand", "source_url"],
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    all_records: list[dict[str, str]] = []

    for year in range(START_YEAR, END_YEAR + 1):
        url = f"{BASE_URL}result{year}.htm"

        print("=" * 80)
        print(f"取得中: {url}")

        try:
            html = fetch_html(url)
        except requests.RequestException as e:
            print(f"取得失敗: {year}年: {e}")
            continue

        records = parse_year_page(html, year, url)

        print(f"{year}年 抽出件数: {len(records)}")

        all_records.extend(records)

    if not all_records:
        print("データを抽出できませんでした。")
        return

    records = remove_duplicates(all_records)
    records.sort(key=lambda x: x["date"])

    save_csv(records)

    print()
    print("CSVを作成しました。")
    print(f"出力先: {OUTPUT_PATH}")
    print(f"件数: {len(records)}")

    print()
    print("先頭10件:")
    for record in records[:10]:
        print(record)

    print()
    print("末尾10件:")
    for record in records[-10:]:
        print(record)


if __name__ == "__main__":
    main()