"""STEP 7 - train the policy on all demos in data/demos (no robot needed).

python step7_train.py
"""
import glob

import numpy as np

import config as C
import policy as P
from features import build_dataset
from path_utils import PushPath


def main():
    import os
    path = PushPath.load(C.PATH_FILE)[0] if os.path.exists(C.PATH_FILE) else None   # only for old demos
    files = sorted(glob.glob(f"{C.DEMO_DIR}/*.npz"))
    if not files:
        raise SystemExit("No demos yet - run step6_demos.py first.")
    demos = [dict(np.load(f)) for f in files]
    X, Y = build_dataset(demos, path)
    names = sorted({str(d.get("obj_name", "unnamed")) for d in demos})
    print(f"objects in the demos: {', '.join(names)}")
    pats = sorted({str(d.get("path_name", "unnamed")) for d in demos})
    print(f"patterns in the demos: {', '.join(pats)}")
    if len(pats) < 3:
        print("Tip: record demos on 3+ different patterns so the policy copes with a NEW pattern.")
    if len(names) < 2:
        print("Tip: record demos with 2-3 different objects (sizes/colours) so the policy copes with a new one.")
    print(f"{len(files)} demos -> {len(X)} training examples (one per photo)")
    if len(X) < 30:
        print("Warning: very little data - record more demos for a reliable policy.")
    model = P.train(X, Y)
    print(f"validation score R^2 = {model[-1].best_validation_score_:.2f}  (1.0 = perfect copy, > 0.6 is usable)")
    P.save(model, C.POLICY_FILE)
    print(f"SAVED {C.POLICY_FILE}. Next: step8_run.py")


if __name__ == "__main__":
    main()
