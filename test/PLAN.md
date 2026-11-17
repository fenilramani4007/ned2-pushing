# AI Project 6: Imitation Learning with the Niryo Ned2

**Task (Prof. Nierhoff):** learn to push an object along a black line on the table towards a goal position using imitation learning. We push the object ourselves with the robot while the webcam on the end effector records video. The video is the model input and the robot movement is the model output. The final evaluation uses a **new path the model has never seen**.

**What this means for us:** the model must not learn *where* our paths were on the table. It has to learn a local skill: "look at the image and push the object along the line ahead". Every decision below follows from that.

**Deadline:** exactly 2 months, so everything is ready by **04.01.2027**. Team of two, and we do every step together.

---

## 1. Design decisions

| Topic | Decision | Reason |
|---|---|---|
| Robot motion | Fixed height just above the table, tool pointing straight down, fixed rotation. Only x and y change. | A round pusher on a round object needs no turning. Fewer things to learn and fewer things that can go wrong. |
| How we demonstrate | Drive the robot with the keyboard in small fixed steps (about 5 mm), not by hand in Free Motion. | Hand-guiding was jerky, the height drifted and our first recordings were empty. The keyboard gives the same kind of step the model will take later. |
| One data sample | Camera image + previous move + the key we pressed (one of 8 directions or "stop") | No timestamp syncing and no noisy labels. |
| Previous move as input | The model also gets the direction of its last step | Paths 5 and 6 cross themselves. At a crossing the image shows a "+", and only the last move says "keep going straight". It also tells the model which way along the line it is going. |
| Model output | Pick a direction (classification), fixed step size | If two moves are both fine, regression averages them into a bad one. |
| Model | ResNet18 pretrained on ImageNet, most layers frozen, small classifier head | Works with a few thousand images. |
| Augmentation | Brightness, colour, blur, small rotations. Left-right flip with mirrored labels. | Lab light differs on evaluation day. The flip doubles the data. |
| Comparison | Hand-coded line follower (baseline) vs behaviour cloning (BC) vs BC + DAgger | Shows the learned model really does something. DAgger fixes drifting. |
| Metrics | Success rate (object reaches the end of the line), mean distance of the object from the line | Measured on held-out paths only. |

## 2. Setup, paths and data

**Object:** the red cylinder for now, but **the exam may use an object of a different colour and size**. The lab kit (`ned2_lab`) is built for this: `object_setup.py` learns the colour from a click (or uses an empty-sheet photo for grey/black/metal objects) and stores the size; the calibration (two heights) works for any object height; the policy sees the tip relative to the object's edge, so it does not depend on the size. Record demos with 2-3 different objects. In simulation a policy trained on 30-50 mm objects pushed new 24 mm and 60 mm objects with 77-90% success after correction rounds (DAgger). White objects on white paper can't be detected.

**Pusher:** the round black tip at the end of the wrist. **Camera:** on the wrist. It sees the object (checked).

**Paths we have** (A4 landscape, black line about 1 cm wide):

| # | Shape | What it teaches | Use |
|---|---|---|---|
| 1 | Straight line | going straight, stopping at the end | train |
| 2 | Arc | one long constant curve | train |
| 3 | S / Z wave with one sharp corner | curves both ways, a sharp turn | **held out (test)** |
| 4 | Long wave with a hairpin and sharp corners | tight turns, many curve types | train |
| 5 | Loop with a crossing | full loop, going straight over a crossing | train |
| 6 | Dashed loop with a crossing | dashed line with gaps, crossing | train |

- **Make 3 to 4 more paths ourselves** with black tape or a thick marker, about 1 cm wide. Include a gentle S-curve, a zigzag, and a dashed straight line or curve. Keep **one of them held out** as a second test path. More shapes = better generalisation to the unseen exam path.
- Ask Prof. Nierhoff whether the exam path is solid or dashed, and whether it has crossings.
- **Tape the paper to the table** at the corners and mark its position, so it never slides during a push.
- Every path has a start end and a goal end. Mark the start with a small dot so we always push in the same direction.

**How many demos:** 5 to 8 per training shape, about 40 to 50 good demos in total. A demo of 300 to 500 mm in 5 mm steps gives 60 to 100 images, so about 4000 images, or 8000 with flipping.
- 1 to 2 **recovery demos** per shape: start with the object slightly off the line and push it back on.
- Mark bad demos right away (`_BAD` folder) instead of deleting them.

## 3. Steps

Each step has a clear "done when" check. We only go to the next step when the check passes.

| # | Step | Script | Done when |
|---|---|---|---|
| 0 | Robot and camera connect | `test.py`, `find_camera.py` (exist) | pose prints, wrist camera at index 1 gives an image ✅ |
| 1 | Camera exposure and pushing pose | `camera_check.py` | at pushing height the image is not washed out, the cap and the line ahead are clear, and the pushing pose (height + rotation) is saved |
| 2 | Keyboard driving, no recording | `teleop.py` | keys move the tip in 8 directions, height stays constant, one step takes under 0.5 s |
| 3 | Recording tool | `record_demos.py` (rewrite on top of `teleop.py`) | one test demo with the cap saved, images and labels checked |
| 4 | Collect demos | — | about 40 to 50 good demos on the training paths |
| 5 | Dataset + training | `dataset.py`, `train.py` | validation accuracy clearly above chance |
| 6 | Baseline line follower | `baseline.py` | pushes the cap along path 1 and path 2 |
| 7 | Model drives the robot | `run_policy.py` | cap pushed along a training path |
| 8 | DAgger round | `run_policy.py` with take-over keys | corrections recorded and the model retrained |
| 9 | Evaluation on held-out paths | `evaluate.py` | results table for baseline / BC / BC + DAgger, 5 runs each |
| 10 | Report + live demo | — | — |

## 4. Timeline (2 months, until 04.01.2027)

| Week | Dates | Steps |
|---|---|---|
| 1 | 04.11 – 10.11 | 1, 2 |
| 2 | 11.11 – 17.11 | 3, make and tape our own paths |
| 3–4 | 18.11 – 01.12 | 4 (switch to the wood block as soon as we get it), write `dataset.py` + `train.py` in parallel |
| 5 | 02.12 – 08.12 | 5, 6 |
| 6 | 09.12 – 15.12 | 7 |
| 7 | 16.12 – 22.12 | 8, 9. **All robot work done before the holidays.** |
| 8 | 23.12 – 01.01 | report and slides (no lab needed) |
| 9 | 02.01 – 04.01 | final check, rehearse the live demo |

Every second week: progress meeting with Prof. Nierhoff. Bring the latest "done when" result.

**Teamwork:** at the robot, one person drives with the keyboard and the other watches the object and keeps a hand on the e-stop. Swap roles every few demos so both of us know every part.

**Risk:** if the wood block arrives late (after about 25.11), we record the training demos with the cap. Then we record a small set with the block and fine-tune on it.

## 5. Safety

- One person always has a hand on the red e-stop while the robot moves on its own.
- The script limits every step to a few mm and keeps the tip inside a fixed box over the paper.
- Calibrate before every session.

## 6. Current status (04.11.2026)

- `test.py`: connection + Free Motion test works.
- `find_camera.py`: wrist camera is index 1. The camera can see the object. The early snapshot `cam_1.jpg` was overexposed, so we check exposure in step 1.
- `record_demos.py`: hand-guiding version. It will be replaced in step 3.
- `data/object_push_20261026_153234`: empty test recording. Can be deleted.
- Paths: 6 sheets received (`ai project 6.pdf`).
- Object: bottle cap 4.4 cm as a stand-in. Wood block not received yet.

## 7. Open questions

- Is the exam path solid or dashed? Does it have crossings?
- Size of the wood block, and when we will get it
- Exact date of the final presentation and of the next meeting
