import argparse
import os
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model


def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def draw_styled_landmarks(image, results, mp_drawing, mp_face_mesh, mp_pose, mp_hands):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.face_landmarks,
            mp_face_mesh.FACEMESH_TESSELATION,
            mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1),
        )
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.left_hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.right_hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )


def extract_keypoints(results):
    pose = (
        np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks
        else np.zeros(33 * 4)
    )
    face = (
        np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
        if results.face_landmarks
        else np.zeros(468 * 3)
    )
    lh = (
        np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )
    rh = (
        np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )
    return np.concatenate([pose, face, lh, rh])


def prob_viz(res, actions, frame):
    colors = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]
    output = frame.copy()
    for i, prob in enumerate(res):
        bar_width = int(prob * 300)
        cv2.rectangle(output, (0, 60 + i * 40), (bar_width, 90 + i * 40), colors[i % len(colors)], -1)
        cv2.putText(
            output,
            f"{actions[i]}: {prob:.2f}",
            (5, 86 + i * 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def main():
    parser = argparse.ArgumentParser(description="Run live sign-language action recognition using webcam.")
    parser.add_argument("--model", default="action.h5", help="Path to trained Keras model file.")
    parser.add_argument("--cam", type=int, default=0, help="Camera index. Usually 0 or 1.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction confidence threshold.")
    args = parser.parse_args()

    actions = np.array(["hello", "thanks", "Lets Rock"])

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model file not found: {os.path.abspath(args.model)}")

    model = load_model(args.model)

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands

    sequence = []
    predictions = []
    sentence = []

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.cam}")

    print("Press Q to quit.")

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Frame read failed, exiting.")
                break

            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results, mp_drawing, mp_face_mesh, mp_pose, mp_hands)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                pred_idx = int(np.argmax(res))
                predictions.append(pred_idx)
                predictions = predictions[-10:]

                # Require stable predictions over recent frames before adding to sentence.
                if predictions:
                    most_common_pred, count = Counter(predictions).most_common(1)[0]
                    if count >= 8 and res[most_common_pred] > args.threshold:
                        predicted_word = actions[most_common_pred]
                        if not sentence or predicted_word != sentence[-1]:
                            sentence.append(predicted_word)
                        sentence = sentence[-5:]

                image = prob_viz(res, actions, image)

            cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
            cv2.putText(
                image,
                " ".join(sentence),
                (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Sign Language Test", image)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
