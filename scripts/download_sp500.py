"""Descarga el cierre diario del S&P 500 (^GSPC) para el benchmark y lo guarda en data/sp500_daily.csv."""
from pathlib import Path

import yfinance as yf

OUT = Path(__file__).resolve().parents[1] / "data" / "sp500_daily.csv"

if __name__ == "__main__":
    px = yf.download("^GSPC", start="2021-12-01", end="2026-05-01", auto_adjust=True, progress=False)
    close = px["Close"].squeeze().rename("Close")
    close.index = close.index.strftime("%Y-%m-%d")
    close.rename_axis("Date").reset_index().to_csv(OUT, index=False)
    print(f"{len(close)} días guardados en {OUT}")
