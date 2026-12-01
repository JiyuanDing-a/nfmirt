"""Run the ECPE five-fold analysis from raw responses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nfmirt.cross_validation import main

if __name__ == "__main__":
    main()
