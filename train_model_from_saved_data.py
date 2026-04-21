import argparse
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint


DATA_PATH = os.path.join("MP_Data")
actions = np.array(["hello", "thanks", "Lets Rock"])
sequence_length = 30


def load_dataset(data_path: str, classes: np.ndarray, frames_per_sequence: int):
    label_map = {label: num for num, label in enumerate(classes)}
    sequences, labels = [], []

    for action in classes:
        action_path = os.path.join(data_path, action)
        if not os.path.isdir(action_path):
            raise FileNotFoundError(f"Missing action folder: {action_path}")

        sequence_dirs = sorted(
            [d for d in os.listdir(action_path) if d.isdigit()],
            key=lambda x: int(x),
        )

        for sequence in sequence_dirs:
            seq_path = os.path.join(action_path, sequence)
            window = []
            missing_frames = []

            for frame_num in range(frames_per_sequence):
                frame_path = os.path.join(seq_path, f"{frame_num}.npy")
                if not os.path.isfile(frame_path):
                    missing_frames.append(frame_num)
                    continue
                window.append(np.load(frame_path))

            if missing_frames:
                raise FileNotFoundError(
                    f"Missing frames in {seq_path}: {missing_frames[:5]}"
                    + ("..." if len(missing_frames) > 5 else "")
                )

            sequences.append(window)
            labels.append(label_map[action])

    return np.array(sequences), to_categorical(labels).astype(int)


def build_model(num_actions: int) -> Sequential:
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation="relu", input_shape=(30, 1662)))
    model.add(LSTM(128, return_sequences=True, activation="relu"))
    model.add(LSTM(64, return_sequences=False, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(num_actions, activation="softmax"))
    model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description="Train sign-language LSTM from saved keypoints.")
    parser.add_argument(
        "--train-all",
        action="store_true",
        help="Train using 100% of the dataset (no validation/test split).",
    )
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs.")
    args = parser.parse_args()

    print("Loading dataset from:", os.path.abspath(DATA_PATH))
    X, y = load_dataset(DATA_PATH, actions, sequence_length)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    os.makedirs("Logs", exist_ok=True)
    callbacks = [TensorBoard(log_dir=os.path.join("Logs"))]

    if args.train_all:
        print("Training mode: 100% dataset (no holdout split)")
        X_train, y_train = X, y
        callbacks.extend(
            [
                EarlyStopping(monitor="loss", patience=25, restore_best_weights=True),
                ModelCheckpoint("action_best.h5", monitor="loss", save_best_only=True),
            ]
        )
        validation_data = None
    else:
        print("Training mode: train/test split (95/5)")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.05, random_state=42, stratify=np.argmax(y, axis=1)
        )
        callbacks.extend(
            [
                EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True),
                ModelCheckpoint("action_best.h5", monitor="val_loss", save_best_only=True),
            ]
        )
        validation_data = (X_test, y_test)

    model = build_model(actions.shape[0])
    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if args.train_all:
        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        print("Final train loss:", float(train_loss))
        print("Final train categorical_accuracy:", float(train_acc))
    else:
        eval_loss, eval_acc = model.evaluate(X_test, y_test, verbose=0)
        print("Final test loss:", float(eval_loss))
        print("Final test categorical_accuracy:", float(eval_acc))
    print("Epochs run:", len(history.history.get("loss", [])))

    model.save("action.h5")
    print("Saved model to:", os.path.abspath("action.h5"))


if __name__ == "__main__":
    main()
