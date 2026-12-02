
import cv2
import mediapipe as mp
import numpy as np

# --------------------------------
# 1. Initialize camera and MediaPipe
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found. Try another index.")
    exit()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

background = None

# Background update speed
BACKGROUND_ALPHA = 0.05

# --------------------------------
# 2. Main loop
# --------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w, c = frame.shape

    # Convert to RGB for MediaPipe
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(frame_rgb)

    # Initialize background
    if background is None:
        background = frame.astype(np.float32)

    # --------------------------------
    # 3. Detect hands
    # --------------------------------

    detected_hands = []

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = hand_landmarks.landmark

            # Thumb tip
            thumb = landmarks[4]

            # Index finger tip
            index = landmarks[8]

            thumb_point = (
                int(thumb.x * w),
                int(thumb.y * h)
            )

            index_point = (
                int(index.x * w),
                int(index.y * h)
            )

            detected_hands.append({
                "thumb": thumb_point,
                "index": index_point,
                "center_x": (thumb_point[0] + index_point[0]) / 2
            })

            # Draw thumb and index points
            cv2.circle(
                frame,
                thumb_point,
                10,
                (255, 0, 0),
                -1
            )

            cv2.circle(
                frame,
                index_point,
                10,
                (0, 255, 0),
                -1
            )

    # --------------------------------
    # 4. Background management
    # --------------------------------

    if len(detected_hands) == 0:

        # No hands detected.
        # Continuously update background.

        cv2.accumulateWeighted(
            frame,
            background,
            BACKGROUND_ALPHA
        )

        status = "BACKGROUND UPDATING"

    else:

        # At least one hand detected.
        # Freeze background.

        status = "BACKGROUND PAUSED"

    background_frame = cv2.convertScaleAbs(background)

    # --------------------------------
    # 5. Create rectangle using hands
    # --------------------------------

    if len(detected_hands) == 2:

        # Sort hands by horizontal position
        detected_hands.sort(
            key=lambda hand: hand["center_x"]
        )

        left_hand = detected_hands[0]
        right_hand = detected_hands[1]

        # Get the two points from each hand
        left_points = [
            left_hand["thumb"],
            left_hand["index"]
        ]

        right_points = [
            right_hand["thumb"],
            right_hand["index"]
        ]

        # Determine upper and lower points
        left_points.sort(key=lambda p: p[1])
        right_points.sort(key=lambda p: p[1])

        # Four rectangle corners
        top_left = left_points[0]
        bottom_left = left_points[1]

        top_right = right_points[0]
        bottom_right = right_points[1]

        corners = np.array([
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ], dtype=np.int32)

        # --------------------------------
        # 6. Create positional mask
        # --------------------------------

        mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        cv2.fillConvexPoly(
            mask,
            corners,
            255
        )

        # Invert mask
        mask_inv = cv2.bitwise_not(mask)

        # Keep current frame outside rectangle
        foreground = cv2.bitwise_and(
            frame,
            frame,
            mask=mask_inv
        )

        # Take background inside rectangle
        background_area = cv2.bitwise_and(
            background_frame,
            background_frame,
            mask=mask
        )

        # Combine
        result = cv2.add(
            foreground,
            background_area
        )

        # Draw rectangle outline
        cv2.polylines(
            result,
            [corners],
            True,
            (0, 255, 0),
            2
        )

        status = "INVISIBILITY ACTIVE"

    else:

        # If only one hand is detected,
        # don't create a rectangle.

        result = frame.copy()

        if len(detected_hands) == 1:
            status = "WAITING FOR SECOND HAND"

    # --------------------------------
    # 7. Display status
    # --------------------------------

    cv2.putText(
        result,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Invisibility Engine", result)
    cv2.imshow("Background", background_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# --------------------------------
# 8. Cleanup
# --------------------------------

cap.release()
hands.close()
cv2.destroyAllWindows()
