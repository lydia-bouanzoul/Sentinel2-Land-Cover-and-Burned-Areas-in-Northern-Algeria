"""Launcher of the Task 5 part 1 demonstration application (A9) from task5_part1/app/.

Run from anywhere:

    python task5_part1/app/task5_app.py                # open the window
    python task5_part1/app/task5_app.py --selftest     # headless prediction + JSON
    python task5_part1/app/task5_app.py --figure demo.png

The implementation lives in src/task5_app.py (next to the rest of the Task 5 code) so it shares the
prediction contract, the U-Net inference API and the evaluator with the other tasks. This launcher only
puts the right root on sys.path: the standalone bundle keeps src/ at the bundle root, while the same
package overlaid in the team repository runs as task5_part1/src.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]            # .../task5_part1
REPO = PKG.parent                                     # bundle root or the team repository
root = PKG if (PKG / 'src' / 'task5_app.py').exists() else REPO
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.task5_app import main  # noqa: E402

if __name__ == '__main__':
    main()
