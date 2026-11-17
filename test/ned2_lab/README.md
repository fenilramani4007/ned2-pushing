# Ned2 pushing project - lab kit (wrist camera version)

Put all files in one folder and run every script from that folder.
Install once:  pip install pyniryo opencv-python numpy scipy scikit-learn joblib

| Step | Command | Robot? |
|---|---|---|
| 1 | python step1_view.py | yes - save the viewing pose |
| 1b | python object_setup.py | yes - click the object (learn colour), type its size |
| 2 | python step2_calibrate.py | yes - object as marker, 8-10 points at TWO heights + table height |
| 3 | python step3_path.py | yes - walk the puck along the line |
| 4 | python step4_track.py | yes - check tracking, tune colour |
| 5 | python step5_follow.py | yes - tip follows the line, no puck |
| 6 | python step6_demos.py | yes - push 10-20 demos with w/a/s/d |
| 7 | python step7_train.py | no |
| 8 | python step8_run.py [--correct] | yes |

Offline check of the learning part:  python sim_check.py
The full step-by-step guide with every key is in the lab guide doc.
Settings: config.py. Values found in the lab are saved to data/setup.json.

## New object (other colour or size)
Run `python object_setup.py` again: click on the object, type its height and diameter.
That's all - no new calibration (if step2 was done at two heights), and the path from step3 still works.
- Coloured objects: found by their colour (any colour, red included).
- White / grey / black / metal objects: switch to background mode (empty-sheet photo, key b, then m).
  Retake the empty photo whenever the sheet or the light changes. White objects on white paper
  cannot be found reliably - avoid them.
- Train with demos from 2-3 different objects; step7 lists the objects in your demos.
