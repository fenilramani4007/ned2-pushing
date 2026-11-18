"""Settings for the Ned2 pushing project. Units: metres and radians (like pyniryo).
Values found during the lab (viewing pose, exposure, puck colour, table height)
are saved automatically to data/setup.json - you don't need to type them here."""

# ---- Connection / camera --------------------------------------------------
ROBOT_IP = "169.254.200.200"        # robot hotspot. Ethernet cable: "169.254.200.200"
CAMERA_INDEX = 0                # the wrist camera (index 1 = laptop webcam)
FRAME_SIZE = (640, 480)
START_EXPOSURE = -6             # Windows camera exposure, -13 dark ... 0 bright

# ---- Arm --------------------------------------------------------------------
ARM_SPEED = 40                  # percent of max speed; lower it if you are nervous
POINT_DOWN = (0.0, 1.57, 0.0)   # roll, pitch, yaw = tool straight down, fixed wrist turn
PUSH_HEIGHT = 0.010             # tip this far above the paper while pushing
TRAVEL_HEIGHT = 0.060           # tip this far above the paper while travelling
STEP = 0.008                    # one push move (w/a/s/d or one policy move) = 8 mm
NUDGE = 0.002                   # i/j/k/l/u/o nudge during calibration = 2 mm
MOVES_PER_LOOK = 4              # moves between two photos (4 x 8 mm = 3.2 cm)
SAFETY_MARGIN = 0.08            # tip must stay within the path area + 8 cm

# ---- Object -----------------------------------------------------------------
# The real values for the object in use are set with object_setup.py (click on it,
# type its size) and saved to data/setup.json. These are only fallbacks.
PUCK_RADIUS = 0.020             # fallback: half the object's diameter (m)
PUCK_HEIGHT = 0.020             # fallback: the object's height (m)
TIP_RADIUS = 0.006              # radius of the white pusher tip (m)
HSV_LOW = (170, 100, 60)        # fallback colour range = red
HSV_HIGH = (10, 255, 255)       # H low > H high means the hue wraps around 0 (needed for red)
MIN_BLOB_AREA = 60              # pixels
BG_THRESH = 40                  # background mode: how different a pixel must be from the empty sheet
BG_CLOSE = 25                   # background mode: gaps up to this many pixels are closed (> line width in px)

# ---- Task -------------------------------------------------------------------
LOOKAHEAD = 0.03                # how far ahead on the line the policy looks
GOAL_TOL = 0.015                # puck this close to the goal = success
OFF_PATH_TOL = 0.04             # puck further than this from the line = stop

# ---- Files ------------------------------------------------------------------
DATA = "data"
SETUP_FILE = "data/setup.json"
CALIB_FILE = "data/calib.npz"
PATH_FILE = "data/path.npz"
BACKGROUND_FILE = "data/background.png"
DEMO_DIR = "data/demos"
POLICY_FILE = "data/policy.joblib"
