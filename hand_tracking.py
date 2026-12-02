
import cv2
import mediapipe as mp
import math
import time

# ---------------------------------
# CAMERA SETUP
# ---------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------------------------
# MEDIAPIPE
# ---------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# ---------------------------------
# WINDOW
# ---------------------------------

WINDOW_NAME = "Gesture Effects"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)

# ---------------------------------
# SETTINGS
# ---------------------------------

COLLISION_DISTANCE = 180

PURPLE_START_RADIUS = 12
PURPLE_MAX_RADIUS = 65
PURPLE_GROWTH_SPEED = 18  # pixels per second

collision_start = None


# ---------------------------------
# HELPERS
# ---------------------------------

def distance(p1, p2):
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


def get_finger_states(lm, w, h):

    points = [
        (int(point.x * w), int(point.y * h))
        for point in lm
    ]

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y

    palm_width = distance(points[5], points[17])
    thumb_distance = distance(points[4], points[5])

    thumb_up = thumb_distance > palm_width * 0.45

    fingers = {
        "thumb": thumb_up,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up
    }

    return fingers, points


def get_palm_center(points):

    ids = [0, 5, 9, 13, 17]

    return (
        sum(points[i][0] for i in ids) // len(ids),
        sum(points[i][1] for i in ids) // len(ids)
    )


# ---------------------------------
# STATIC RED / BLUE ORBS
# ---------------------------------

def draw_static_orb(frame, center, color, size=16):

    overlay = frame.copy()

    # Soft outer glow
    cv2.circle(
        overlay,
        center,
        size * 3,
        color,
        -1
    )

    overlay = cv2.GaussianBlur(
        overlay,
        (31, 31),
        0
    )

    frame[:] = cv2.addWeighted(
        frame,
        0.75,
        overlay,
        0.45,
        0
    )

    # Orb body
    cv2.circle(
        frame,
        center,
        size,
        color,
        -1
    )

    # Bright center
    cv2.circle(
        frame,
        center,
        max(3, size // 3),
        (255, 255, 255),
        -1
    )


# ---------------------------------
# PURPLE COLLISION ORB
# ---------------------------------

def draw_purple_collision(frame, center, radius):

    overlay = frame.copy()

    purple = (220, 0, 255)

    # Expanding energy rings
    for multiplier in [1.4, 1.8, 2.3]:

        ring_radius = int(radius * multiplier)

        cv2.circle(
            overlay,
            center,
            ring_radius,
            purple,
            2
        )

    # Outer glow
    cv2.circle(
        overlay,
        center,
        radius,
        purple,
        -1
    )

    overlay = cv2.GaussianBlur(
        overlay,
        (31, 31),
        0
    )

    frame[:] = cv2.addWeighted(
        frame,
        0.65,
        overlay,
        0.75,
        0
    )

    # Solid orb
    cv2.circle(
        frame,
        center,
        radius,
        purple,
        -1
    )

    # Bright core
    cv2.circle(
        frame,
        center,
        max(4, radius // 3),
        (255, 255, 255),
        -1
    )


# ---------------------------------
# MAIN LOOP
# ---------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Camera frame not received")
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    current_time = time.time()

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    red_orbs = []
    blue_orbs = []

    # ---------------------------------
    # HAND DETECTION
    # ---------------------------------

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            lm = hand_landmarks.landmark

            fingers, points = get_finger_states(
                lm,
                w,
                h
            )

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2,
                    circle_radius=2
                ),
                mp_draw.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2
                )
            )

            index = fingers["index"]
            middle = fingers["middle"]
            ring = fingers["ring"]
            pinky = fingers["pinky"]

            # ---------------------------------
            # RED ORB: TWO FINGERS
            # ---------------------------------

            peace_gesture = (
                index and middle and
                not ring and not pinky
            )

            if peace_gesture:

                index_tip = points[8]
                middle_tip = points[12]

                red_center = (
                    (index_tip[0] + middle_tip[0]) // 2,
                    (index_tip[1] + middle_tip[1]) // 2
                )

                red_orbs.append(red_center)

            # ---------------------------------
            # BLUE ORB: OPEN HAND
            # ---------------------------------

            all_fingers = all(fingers.values())

            if all_fingers:

                blue_center = get_palm_center(points)

                blue_orbs.append(blue_center)

    # ---------------------------------
    # COLLISION DETECTION
    # ---------------------------------

    collision = False
    collision_center = None

    if red_orbs and blue_orbs:

        # Find the closest red and blue orb pair
        closest_pair = None
        closest_distance = float("inf")

        for red in red_orbs:

            for blue in blue_orbs:

                d = distance(red, blue)

                if d < closest_distance:
                    closest_distance = d
                    closest_pair = (red, blue)

        if closest_pair and closest_distance <= COLLISION_DISTANCE:

            collision = True

            red, blue = closest_pair

            collision_center = (
                (red[0] + blue[0]) // 2,
                (red[1] + blue[1]) // 2
            )

    # ---------------------------------
    # RENDER EFFECTS
    # ---------------------------------

    if collision:

        # Start expansion only when collision begins
        if collision_start is None:
            collision_start = current_time

        elapsed = current_time - collision_start

        radius = min(
            PURPLE_START_RADIUS + int(elapsed * PURPLE_GROWTH_SPEED),
            PURPLE_MAX_RADIUS
        )

        draw_purple_collision(
            frame,
            collision_center,
            radius
        )

        status = "ENERGY COLLISION"

    else:

        # Reset collision animation
        collision_start = None

        # Show individual red orbs
        for center in red_orbs:

            draw_static_orb(
                frame,
                center,
                (0, 0, 255),
                16
            )

        # Show individual blue orbs
        for center in blue_orbs:

            draw_static_orb(
                frame,
                center,
                (255, 100, 0),
                18
            )

        if red_orbs and blue_orbs:
            status = "ENERGY READY"

        elif red_orbs:
            status = "RED ENERGY"

        elif blue_orbs:
            status = "BLUE ENERGY"

        else:
            status = "WAITING FOR GESTURE"

    # ---------------------------------
    # STATUS
    # ---------------------------------

    cv2.putText(
        frame,
        status,
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

    elif key == ord('f'):

        current = cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN
        )

        if current == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL
            )
        else:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )


# ---------------------------------
# CLEANUP
# ---------------------------------

cap.release()
hands.close()
cv2.destroyAllWindows()
