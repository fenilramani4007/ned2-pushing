"""STEP 8 - the robot pushes the puck by itself.

python step8_run.py            autonomous (q in the camera window stops it)
python step8_run.py --correct  before every push you see the planned moves (pink arrows):
    ENTER    OK, do these moves
    w a s d  take over: push yourself (like step 6), SPACE = done, look again
    b        put the tip behind the puck again
    q / Esc  stop
  The run is saved as a new demo -> run step7_train.py again (this is DAgger).
Keep a hand near the emergency stop.
"""
import argparse

import cv2

import config as C
import lab
import policy as P
from features import label_to_moves, observation
from path_utils import PushPath
from pusher import Session

MAX_LOOKS = 60


def run(correct):
    path, _ = PushPath.load(C.PATH_FILE)
    model = P.load(C.POLICY_FILE)
    ses = Session(path)
    print(__doc__)
    input("Put the puck at the START of the line, then Enter...")
    result, behind, empty, missing = "stopped", False, 0, 0
    try:
        for n in range(MAX_LOOKS):
            img, puck, dist = ses.look()
            if puck is None:
                missing += 1
                if missing >= 3:
                    result = "puck lost"; break
                continue
            missing = 0
            if ses.at_goal(puck):
                result = f"GOAL REACHED after {n} photos"; break
            if dist > C.OFF_PATH_TOL:
                result = f"puck left the line ({dist*1000:.0f} mm)"; break

            tip0 = ses.place(puck, behind or empty >= 2).copy()
            behind = False
            moves = label_to_moves(P.act(model, observation(puck, tip0, path, ses.s, ses.r_obj)), path, ses.s)
            empty = empty + 1 if not moves else 0
            info = [f"photo {n} | progress {ses.s/path.length:.0%} | off-line {dist*1000:.0f} mm"]
            ses.draw(img, puck, info + (["ENTER do it | w/a/s/d take over | b behind | q stop"]
                                        if correct else ["q stop"]), moves)
            cv2.imshow("STEP 8 - policy", img)
            k = lab.key(0 if correct else 300)
            if k in (ord("q"), lab.KEY_ESC):
                break
            if k == ord("b"):
                behind = True; continue
            if correct and k in lab.WASD:          # human takes over this cycle
                moves = []
                while len(moves) < C.MOVES_PER_LOOK:
                    if k in lab.WASD:
                        step = ses.mapping.image_dir(ses.tip, lab.WASD[k]) * C.STEP
                        ses.move(step); moves.append(step)
                    elif k == ord(" "):
                        break
                    if len(moves) < C.MOVES_PER_LOOK:
                        k = lab.key(0)
                ses.record(puck, tip0, moves)
                continue
            for m in moves:
                ses.move(m)
            ses.record(puck, tip0, moves)
    except KeyboardInterrupt:
        pass
    print("Result:", result)
    if correct:
        ses.save_demo("_corr")
        print("Retrain with step7_train.py, then run again.")
    ses.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--correct", action="store_true")
    run(ap.parse_args().correct)
