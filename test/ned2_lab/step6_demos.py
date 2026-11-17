"""STEP 6 - record demonstrations: YOU push the puck to the goal with the keyboard.

Every cycle: the arm goes up and takes a photo, then goes down behind the puck.
Then you make up to 4 moves (8 mm each) - after 4 it looks again by itself.
Click the camera window first:
  w a s d  move the tip 8 mm UP / LEFT / DOWN / RIGHT  *as seen in the photo*
  SPACE    look again now (fewer than 4 moves)
  b        put the tip behind the puck again (when you are on the wrong side)
  g        goal reached -> SAVE this demo
  x        throw this demo away
  q / Esc  quit (the current demo is NOT saved)
Good demos: short, steady pushes; keep the puck on the line; on curves push a bit
towards the inside. Record 10-20 demos and start from slightly different spots.
"""
import cv2
import numpy as np

import config as C
import lab
from path_utils import PushPath
from pusher import Session


def one_demo(ses):
    behind, last = False, ""
    while True:
        img, puck, dist = ses.look()
        if puck is None:
            last = "puck NOT found - fix it, then SPACE"
            ses.draw(img, None, [last, "q quit"]); cv2.imshow("STEP 6 - demos", img)
            while (k := lab.key(0)) not in (ord(" "), ord("q"), lab.KEY_ESC):
                pass
            if k == ord(" "):
                continue
            return "quit"
        if ses.at_goal(puck):
            ses.draw(img, puck, ["GOAL REACHED  ->  g save | x discard"]); cv2.imshow("STEP 6 - demos", img)
            while (k := lab.key(0)) not in (ord("g"), ord("x"), ord("q"), lab.KEY_ESC):
                pass
            return {ord("g"): "save", ord("x"): "discard"}.get(k, "quit")

        tip0 = ses.place(puck, behind).copy()
        behind, moves = False, []
        while len(moves) < C.MOVES_PER_LOOK:
            view = img.copy()
            ses.draw(view, puck, [f"moves {len(moves)}/{C.MOVES_PER_LOOK} | off-line {dist*1000:.0f} mm | "
                                  f"progress {ses.s/ses.path.length:.0%}",
                                  "w/a/s/d move | SPACE look | b behind | g goal | x discard | q quit"])
            cv2.imshow("STEP 6 - demos", view)
            k = lab.key(0)
            if k in lab.WASD:
                step = ses.mapping.image_dir(ses.tip, lab.WASD[k]) * C.STEP
                ses.move(step); moves.append(step)
            elif k == ord(" "):
                break
            elif k == ord("b"):
                behind = True; break
            elif k in (ord("g"), ord("x"), ord("q"), lab.KEY_ESC):
                ses.record(puck, tip0, moves)
                return {ord("g"): "save", ord("x"): "discard"}.get(k, "quit")
        ses.record(puck, tip0, moves)


def main():
    path, _ = PushPath.load(C.PATH_FILE)
    ses = Session(path)
    print(__doc__)
    try:
        while True:
            ses.robot.to_view()
            if input("Put the puck at the START of the line, then Enter (or q + Enter to stop): ").strip() == "q":
                break
            ses.s, ses.tip = None, None
            ses.log = {"puck": [], "tip": [], "moves": [], "n_moves": []}
            result = one_demo(ses)
            if result == "save":
                ses.save_demo()
            elif result == "discard":
                print("demo thrown away")
            else:
                break
    finally:
        ses.close()


if __name__ == "__main__":
    main()
