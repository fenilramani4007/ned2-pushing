"""STEP 5 - safety test WITHOUT the puck: the tip drives along the line at pushing height.

Take the puck off the sheet. Keep a hand near the emergency stop.
Watch: does the tip stay above the black line, close to the paper but not touching?
Ctrl+C in the terminal stops it (the arm lifts and goes back up).
"""
import numpy as np

import config as C
import lab
from path_utils import PushPath


def main():
    path, _ = PushPath.load(C.PATH_FILE)
    robot = lab.Robot()
    print(__doc__)
    input("Puck removed from the sheet? Press Enter to start...")
    try:
        robot.lower_at(path.start)
        for s in np.arange(0.0, path.length, 0.015):     # a point every 1.5 cm
            robot.push_to(path.point(s))
        robot.push_to(path.goal)
        print("Done. If the tip followed the line: next step6_demos.py")
    except KeyboardInterrupt:
        print("stopped")
    except lab.MoveFailed as e:
        print(f"Robot stopped ({e}). Collision cleared - check the table height (step 2, z).")
    finally:
        try:
            robot.to_view()
        except lab.MoveFailed:
            pass
        robot.close()


if __name__ == "__main__":
    main()
