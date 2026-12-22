"""Generate a three-component volume and a vertical receiver line from a prescribed shot."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "engine/multiscale"))
    from forecast import main
    main()
