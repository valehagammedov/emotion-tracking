import cv2
import mediapipe as mp
from deepface import DeepFace
import numpy as np
from collections import deque, Counter
from playsound import playsound

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

N = 10
buffer = deque(maxlen=N)

label_map = {
    'happy':'Happy', 'sad':'Sad', 'angry':'Angry', 'surprise':'Surprised',
    'neutral':'Neutral', 'fear':'Fear', 'disgust':'Disgust'
}

def get_face_from_landmarks(frame, landmarks):
    h, w, _ = frame.shape
    xs = [int(p.x * w) for p in landmarks.landmark]
    ys = [int(p.y * h) for p in landmarks.landmark]
    x1, x2 = max(0, min(xs) - 10), min(w, max(xs) + 10)
    y1, y2 = max(0, min(ys) - 10), min(h, max(ys) + 10)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return frame[y1:y2, x1:x2]

def majority_label(buf):
    if not buf:
        return "Neutral"
    cnt = Counter(buf)
    return cnt.most_common(1)[0][0]

frame_count = 0
emotion_result = None

with face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        screen_w, screen_h = 1280, 720
        frame = cv2.resize(frame, (screen_w, screen_h))

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        frame_count += 1

        if frame_count % 5 == 0:
            if result.multi_face_landmarks:
                for landmarks in result.multi_face_landmarks:
                    face_crop = get_face_from_landmarks(frame, landmarks)
                    if face_crop is None:
                        continue
                    try:
                        analysis = DeepFace.analyze(
                            face_crop, actions=['emotion'],
                            enforce_detection=False, detector_backend='opencv'
                        )
                        if isinstance(analysis, list):
                            analysis = analysis[0]
                        emotion_result = analysis['dominant_emotion']
                    except Exception:
                        pass
        if emotion_result:
            buffer.append(emotion_result)
        smoothed = majority_label(buffer)
        color_map = {
            'Happy': (0,255,0), 'Sad': (255,0,0), 'Angry': (0,0,255),
            'Surprised': (0,255,255), 'Neutral': (200,200,200),
            'Fear': (128,0,128), 'Disgust': (0,128,0)
        }
        if(emotion_result == "angry"):
            print("User is angry")
            playsound()
        if(emotion_result == "happy"):
            print("User is happy")
        if(emotion_result == "sad"):
            print("User is sad")
        display_label = label_map.get(smoothed, smoothed.capitalize())
        color = color_map.get(display_label, (255,255,255))

        cv2.rectangle(frame, (frame.shape[1]-260, 0), (frame.shape[1], 120), (0,0,0), -1)
        cv2.putText(frame, "Emotion:", (frame.shape[1]-250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, display_label, (frame.shape[1]-250, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        cv2.imshow("Face Mesh + Emotion (smoothed)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
