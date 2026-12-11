import cv2
import mediapipe as mp

hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        for h in res.multi_hand_landmarks:
            draw.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)
        cv2.putText(frame, "HAND FOUND", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
import os; os.environ["GEMINI_API_KEY"] = "AQ.Ab8RN6I8e2jSxRtWgYhJ2bbawWKW7KArfI0rjv27whQWufCaZg"

