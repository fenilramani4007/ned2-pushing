# AI Project 6: Imitation learning with the Niryo Ned2

Teach a Niryo Ned2 robot to push an object along a black line, by copying our keyboard demonstrations.

- **Lab guide (every step, every key):** open `test/LAB_GUIDE.html` in a browser
- **Plan and decisions:** `test/PLAN.md`
- **Code:** `test/ned2_lab/` (run every script from inside this folder)

## First-time setup (Windows, Python 3.11)

```
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd test\ned2_lab
python sim_check.py        # offline check, no robot needed
```

## Getting the latest version

```
git pull
```

## Saving and sharing your changes

```
git add -A
git commit -m "what you changed"
git pull
git push
```

## Rules for working together

- **Only the laptop at the robot commits `test/ned2_lab/data/`** (calibration, lines, demos, trained policy).
  These files can't be merged. If both of you change them, one version is lost.
- Always `git pull` before you start, and `git push` at the end of every lab session.
  The pushed `data/` folder is also our backup.
- Never delete demos. Move bad ones into `test/ned2_lab/data/demos/_BAD/`.
