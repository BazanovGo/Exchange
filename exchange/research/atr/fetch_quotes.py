"""Котировки: релиз quotes-2026-12-15 репозитория BazanovGo/AlfaNadzor (MOEX AlgoPack, минутные свечи по
каждому контракту). Архивы сверяются по SHA-256 и распаковываются в каталог ATR_QUOTES. В git котировки не кладутся:
~700 МБ, условия правообладателя.

    ATR_QUOTES=/path/to/quotes python fetch_quotes.py
"""
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/BazanovGo/AlfaNadzor/releases/download/quotes-2026-12-15/"
SHA = {
    "BR": "ce8217d6440c75170a853a683728ad64423439a8218f36ab0ffc767df17aca40",
    "NG": "c185bd2e00f35f05323e9ef7550527dbb975ce1d56a228f296937d6ce69f666a",
    "GOLD": "66d61631d89dd3be3d77cfdad72b40594d08c2a9b408a696d7fbbbdef3f047ea",
    "Si": "09bb680bd1fa545b015b2078187f1802b0ec8cfe6d1691bfd3da26432f3cfdbe",
    "MXI": "88f94afecc0566ec4ecba612bd555ad68576f71515292a24d4dd00cd2a4dcca9",
    "UCNY": "4ec8a493dd90efb32db620696b914085d27c4d4474c7d1d4e2545ffe9b7c884d",
    "TTF": "36ba13f368d0855331f6659656af10fdc96d532dac52dfd6fb6d411dbfbcb2f5",
    "COFFEE": "d652be7ca2b524601a42e588060c0291310196851ecc5d1c12ba306ce2c7e78f",
    "alias_fragments": "9011af6e0bfc4f6549641cc99a0d903fe2ce3cf529f75cf2e41ef2716e274d1d",
}


def main():
    root = Path(os.environ.get("ATR_QUOTES", Path(__file__).parent / "quotes"))
    for k, sha in SHA.items():
        z = root / f"{k}.zip"
        if not z.exists():
            z.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL + z.name, z)
        if hashlib.sha256(z.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{z}: контрольная сумма не совпала")
        with zipfile.ZipFile(z) as f:
            f.extractall(root / "x" / k)
        print(k, "ok")


if __name__ == "__main__":
    main()
