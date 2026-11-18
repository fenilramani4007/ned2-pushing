"""ROBOT CHECK - when every move fails with 'collision or motor not able to follow'.

python robot_check.py
Prints the robot's own status, then tries ONE tiny move (base turns 3 degrees and back).
Keep a hand near the emergency stop. Send the whole output.
"""
import time

import numpy as np

import lab


def main():
    from pyniryo import NiryoRobot
    from pyniryo.api.exceptions import NiryoRobotException
    ip = lab.find_robot_ip()
    print(f"Connecting to {ip} ...")
    r = NiryoRobot(ip)
    try:
        hw = r.get_hardware_status()
        print("\n--- robot status ---")
        print("error message      :", repr(hw.error_message) or "-")
        print("calibration needed :", hw.calibration_needed, "| in progress:", hw.calibration_in_progress)
        print("hardware errors    :", getattr(hw, "hardware_errors", "?"))
        print("error messages     :", getattr(hw, "hardware_errors_message", "?"))
        print("motor temperatures :", list(zip(hw.motor_names, hw.motors_temperature)))
        print("motor voltages     :", [round(v, 1) for v in hw.motors_voltage])
        print("RPi temperature    :", hw.rpi_temperature)
        print("learning mode      :", r.get_learning_mode())
        print("tool (TCP)         :", r.get_tcp() if hasattr(r, "get_tcp") else "?")
        j = [float(v) for v in r.get_joints()]
        print("joints (deg)       :", np.round(np.degrees(j), 1).tolist())
        p = r.get_pose()
        print("tip position (mm)  :", round(p.x * 1000), round(p.y * 1000), round(p.z * 1000))
        view = lab.load_setup().get("view_joints")
        if view:
            print("viewing pose (deg) :", np.round(np.degrees(view), 1).tolist())

        print("\n--- clearing collision, then calibrate ---")
        r.clear_collision_detected()
        r.calibrate_auto()
        r.set_learning_mode(False)
        r.set_arm_max_velocity(30)

        print("\n--- tiny test move: base turns 3 degrees and back ---")
        input("Hand on the emergency stop, nothing near the arm. Press Enter...")
        from pyniryo import JointsPosition
        j = [float(v) for v in r.get_joints()]
        for k, delta in enumerate((np.radians(3), 0.0)):
            target = list(j)
            target[0] += delta
            try:
                r.move(JointsPosition(*target))
                print(f"  move {k + 1}: OK")
            except NiryoRobotException as e:
                print(f"  move {k + 1}: FAILED -> {str(e).strip().splitlines()[-1]}")
                r.clear_collision_detected()
                break
            time.sleep(0.3)
    finally:
        r.close_connection()


if __name__ == "__main__":
    main()
