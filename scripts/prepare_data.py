"""Resample and cut every dataset into 1-second, 16 kHz windows under data/cache/.

    python scripts/prepare_data.py --esc50 data/raw/ESC-50 --itu data/raw/itu
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneaudio import esc50, itu

ap = argparse.ArgumentParser()
ap.add_argument("--esc50", help="ESC-50 checkout (git clone https://github.com/karolpiczak/ESC-50)")
ap.add_argument("--itu", help="unzipped ITU ARIS acoustic drone dataset")
ap.add_argument("--out", default="data/cache")
a = ap.parse_args()
if a.esc50:
    print("ESC-50 ->", esc50.prepare(a.esc50, a.out))
if a.itu:
    print("ITU ARIS ->", itu.prepare(a.itu, a.out))
