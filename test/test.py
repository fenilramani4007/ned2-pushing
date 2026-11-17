# test_connection.py   (pip install pyniryo opencv-python)
import time
import cv2
from pyniryo import NiryoRobot

ROBOT_IP = "10.10.10.10"  

robot = NiryoRobot(ROBOT_IP)
robot.calibrate_auto()          # arm moves – keep the area clear
print("Pose:", robot.get_pose())

# Free Motion: move the arm by hand and watch the pose change
robot.set_learning_mode(True)
for _ in range(10):
    print(robot.get_pose())
    time.sleep(0.5)

# Check the wrist webcam (0 = laptop camera, try 1 or 2 for the USB one)
cam = cv2.VideoCapture(1)
ok, frame = cam.read()
print("Camera OK:", ok, frame.shape if ok else "")
if ok:
    cv2.imwrite("camera_test.jpg", frame)
cam.release()

robot.close_connection()