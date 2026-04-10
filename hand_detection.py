import os
import cv2
import mediapipe as mp

# ==============================
# Hapus warning dari TensorFlow / Mediapipe
# ==============================
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ==============================
# Inisialisasi Mediapipe Hands
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# ==============================
# Fungsi: Mengenali gesture tangan
# ==============================
def recognize_gesture(hand_landmarks):
    lm = hand_landmarks.landmark

    # Posisi ujung jari (TIP)
    ujung_jempol = lm[mp_hands.HandLandmark.THUMB_TIP]
    ujung_telunjuk = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    ujung_jariTengah = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ujung_jariManis = lm[mp_hands.HandLandmark.RING_FINGER_TIP]
    ujung_kelingking = lm[mp_hands.HandLandmark.PINKY_TIP]

    # Posisi sendi PIP untuk telapak
    pip_telunjuk = lm[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    pip_jariTengah = lm[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    pip_jariManis = lm[mp_hands.HandLandmark.RING_FINGER_PIP]
    pip_kelingking = lm[mp_hands.HandLandmark.PINKY_PIP]
    
    # ===== Telapak Tangan Terbuka =====
    if (ujung_telunjuk.y < pip_telunjuk.y and
        ujung_jariTengah.y < pip_jariTengah.y and
        ujung_jariManis.y < pip_jariManis.y and
        ujung_kelingking.y < pip_kelingking.y):
        ibu_jari_ip = lm[mp_hands.HandLandmark.THUMB_IP]
        if ujung_jempol.x < ibu_jari_ip.x or ujung_jempol.x > ibu_jari_ip.x:
            return "Telapak Tangan Terbuka"
    
    # ===== Peace Sign =====
    if (ujung_telunjuk.y < ujung_jempol.y and
        ujung_jariTengah.y < ujung_jempol.y and
        ujung_jariManis.y > ujung_jempol.y and
        ujung_kelingking.y > ujung_jempol.y):
        return "Peace Sign"

    # ===== Fist =====
    if (ujung_jempol.y > ujung_telunjuk.y and
        ujung_jempol.y > ujung_jariTengah.y and
        ujung_jempol.y > ujung_jariManis.y and
        ujung_jempol.y > ujung_kelingking.y):
        return "Fist"

    # ===== Metal Sign =====
    if (ujung_telunjuk.y < ujung_jempol.y and
        ujung_kelingking.y < ujung_jempol.y and
        ujung_jariTengah.y > ujung_jempol.y and
        ujung_jariManis.y > ujung_jempol.y):
        return "Metal"
    
    return "Gesture tidak diketahui"

# ==============================
# Fungsi: Deteksi tangan & gambar hasil
# ==============================
def detect_hand_gesture(image, hand):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hand.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            gesture = recognize_gesture(hand_landmarks)
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.putText(image, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 0, 0), 2, cv2.LINE_AA)

    return image

# ==============================
# Main: Buka kamera
# ==============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Tidak dapat membuka kamera")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Gagal menangkap frame")
        break

    frame = detect_hand_gesture(frame, hands)
    cv2.imshow("Hand Gesture Recognition - Mediapipe + OpenCV", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
