import os
import json
import tempfile
from pathlib import Path

import mlflow
import mlflow.tensorflow
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import kagglehub

from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix


load_dotenv()


IMG_SIZE = int(os.getenv("IMG_SIZE", 299))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
EPOCHS = int(os.getenv("EPOCHS", 10))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "ResNet50_Radio_Covid")
MODEL_PREFIX = os.getenv("MODEL_PREFIX", "ResNet50")
REGISTER_MODELS = os.getenv("REGISTER_MODELS", "true").lower() == "true"

SCENARIOS = [s.strip() for s in os.getenv("SCENARIOS", "S7,S8").split(",") if s.strip()]
KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "ilyesrayankechiouche/covid-s7-s8-preprocessed")


class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, df, batch_size=16, img_size=299, shuffle=True):
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.df))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.df) / self.batch_size))

    def __getitem__(self, index):
        batch_idx = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        batch = self.df.iloc[batch_idx]
        X, y = [], []

        for _, row in batch.iterrows():
            if pd.notna(row.get("image_path")) and os.path.exists(row["image_path"]):
                img = tf.keras.utils.img_to_array(
                    tf.keras.utils.load_img(
                        row["image_path"],
                        target_size=(self.img_size, self.img_size)
                    )
                )
            else:
                img = np.array(row["image_array"], dtype=np.float32)

                if img.ndim == 2:
                    img = img[..., np.newaxis]

                img = tf.image.resize(img, (self.img_size, self.img_size))

                if img.shape[-1] == 1:
                    img = tf.image.grayscale_to_rgb(img)
                elif img.shape[-1] != 3:
                    img = img[..., :3]

            if pd.notna(row.get("mask_path")) and os.path.exists(row["mask_path"]):
                mask = tf.keras.utils.img_to_array(
                    tf.keras.utils.load_img(
                        row["mask_path"],
                        color_mode="grayscale",
                        target_size=(self.img_size, self.img_size)
                    )
                )
                if mask.ndim == 2:
                    mask = mask[..., np.newaxis]

                mask = tf.image.resize(mask, (self.img_size, self.img_size))
                img = img * mask

            X.append(img)
            y.append(row["label"])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def configure_kaggle_credentials():
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")

    if not username or not key:
        raise EnvironmentError(
            "KAGGLE_USERNAME et KAGGLE_KEY doivent être définis dans l'environnement."
        )

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    kaggle_json_path = kaggle_dir / "kaggle.json"
    with open(kaggle_json_path, "w", encoding="utf-8") as f:
        json.dump({"username": username, "key": key}, f)

    os.chmod(kaggle_json_path, 0o600)
    print("✅ Credentials Kaggle configurés.")


def download_dataset():
    print(f"📥 Téléchargement du dataset Kaggle: {KAGGLE_DATASET}")
    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"✅ Dataset téléchargé dans: {dataset_path}")
    return Path(dataset_path)


def find_pickle_file(base_path: Path, filename: str) -> Path:
    direct = base_path / filename
    if direct.exists():
        return direct

    matches = list(base_path.rglob(filename))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Impossible de trouver {filename} dans {base_path}")


def load_scenarios_from_kaggle(dataset_path: Path):
    mapping = {
        "S7": "s7_df_reduced.pkl",
        "S8": "s8_df_reduced.pkl",
    }

    scenario_paths = {}
    for scenario_name in SCENARIOS:
        if scenario_name not in mapping:
            raise ValueError(f"Scénario non supporté: {scenario_name}")
        pickle_path = find_pickle_file(dataset_path, mapping[scenario_name])
        scenario_paths[scenario_name] = pickle_path
        print(f"✅ {scenario_name}: trouvé à {pickle_path}")
    return scenario_paths


def build_model(img_size: int, num_classes: int) -> tf.keras.Model:
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_confusion_matrix(cm, class_names, scenario_name):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    ax.set_title(f"Confusion Matrix - {scenario_name}")
    fig.colorbar(im)
    plt.tight_layout()

    tmp_path = Path(tempfile.gettempdir()) / f"confusion_matrix_{scenario_name}.png"
    plt.savefig(tmp_path)
    plt.close()
    return str(tmp_path)


def save_training_curves(history, scenario_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(history.history["loss"], label="Train Loss")
    ax1.plot(history.history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Model Loss - {scenario_name}")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history["accuracy"], label="Train Accuracy")
    ax2.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Model Accuracy - {scenario_name}")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    tmp_path = Path(tempfile.gettempdir()) / f"training_curves_{scenario_name}.png"
    plt.savefig(tmp_path)
    plt.close()
    return str(tmp_path)


def main():
    configure_kaggle_credentials()
    
    # Vérifier si les pickles existent déjà localement dans /app/data
    local_data_path = Path("/app/data")
    s7_local = local_data_path / "s7_df_reduced.pkl"
    s8_local = local_data_path / "s8_df_reduced.pkl"

    if s7_local.exists() and s8_local.exists():
        print("✅ Pickles trouvés localement, skip du téléchargement Kaggle.")
        dataset_path = local_data_path
    else:
        print("⚠️ Pickles non trouvés localement, téléchargement depuis Kaggle...")
        dataset_path = download_dataset()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    mlflow.tensorflow.autolog(
        log_models=False,
        log_datasets=False,
        checkpoint=False,
        log_input_examples=False,
        log_model_signatures=False,
    )

    if mlflow.active_run() is not None:
        mlflow.end_run()

    scenario_paths = load_scenarios_from_kaggle(dataset_path)

    for name, pickle_path in scenario_paths.items():
        df = pd.read_pickle(pickle_path)
        print(f"✅ {name}: {len(df)} images chargées")
        with mlflow.start_run(run_name=f"{MODEL_PREFIX}_{name}") as run:
            print(f"\n=== Scénario {name} ===")
            print(f"🔄 MLflow Run ID: {run.info.run_id}")

            mlflow.log_param("scenario", name)
            mlflow.log_param("img_size", IMG_SIZE)
            mlflow.log_param("batch_size", BATCH_SIZE)
            mlflow.log_param("epochs", EPOCHS)
            mlflow.log_param("optimizer", "adam")
            mlflow.log_param("base_model", "ResNet50")
            mlflow.log_param("num_samples", len(df))
            mlflow.log_param("kaggle_dataset", KAGGLE_DATASET)

            le = LabelEncoder()
            df = df.copy()
            df["label"] = le.fit_transform(df["classe"])
            num_classes = len(le.classes_)

            mlflow.log_param("num_classes", num_classes)
            mlflow.log_param("classes", json.dumps(le.classes_.tolist()))

            train_df, test_df = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["label"],
            )

            mlflow.log_param("train_samples", len(train_df))
            mlflow.log_param("test_samples", len(test_df))

            train_gen = DataGenerator(train_df, BATCH_SIZE, IMG_SIZE)
            test_gen = DataGenerator(test_df, BATCH_SIZE, IMG_SIZE, shuffle=False)

            model = build_model(IMG_SIZE, num_classes)

            trainable_params = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
            mlflow.log_param("trainable_params", trainable_params)

            history = model.fit(
                train_gen,
                epochs=EPOCHS,
                validation_data=test_gen,
                verbose=1
            )

            for epoch in range(len(history.history["loss"])):
                mlflow.log_metric("train_loss", history.history["loss"][epoch], step=epoch)
                mlflow.log_metric("train_accuracy", history.history["accuracy"][epoch], step=epoch)
                mlflow.log_metric("val_loss", history.history["val_loss"][epoch], step=epoch)
                mlflow.log_metric("val_accuracy", history.history["val_accuracy"][epoch], step=epoch)

            print("\n📊 Évaluation sur le test set...")
            y_pred_probs = model.predict(test_gen, verbose=1)
            y_pred = np.argmax(y_pred_probs, axis=1)
            y_true = test_df["label"].values

            test_accuracy = float(np.mean(y_pred == y_true))
            mlflow.log_metric("test_accuracy", test_accuracy)

            report = classification_report(
                y_true,
                y_pred,
                target_names=le.classes_,
                output_dict=True
            )

            for class_name in le.classes_:
                mlflow.log_metric(f"{class_name}_precision", report[class_name]["precision"])
                mlflow.log_metric(f"{class_name}_recall", report[class_name]["recall"])
                mlflow.log_metric(f"{class_name}_f1-score", report[class_name]["f1-score"])

            mlflow.log_metric("macro_avg_f1", report["macro avg"]["f1-score"])
            mlflow.log_metric("weighted_avg_f1", report["weighted avg"]["f1-score"])

            cm = confusion_matrix(y_true, y_pred)
            confusion_matrix_path = save_confusion_matrix(cm, le.classes_, name)
            training_curves_path = save_training_curves(history, name)

            mlflow.log_artifact(confusion_matrix_path)
            mlflow.log_artifact(training_curves_path)

            label_map_path = Path(tempfile.gettempdir()) / f"label_encoder_{name}.json"
            with open(label_map_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "classes": le.classes_.tolist(),
                        "class_to_index": {cls: int(idx) for idx, cls in enumerate(le.classes_)},
                        "index_to_class": {str(idx): cls for idx, cls in enumerate(le.classes_)},
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            mlflow.log_artifact(str(label_map_path), artifact_path="metadata")

            registered_model_name = f"{MODEL_PREFIX}_{name}"

            if REGISTER_MODELS:
                mlflow.tensorflow.log_model(
                    model,
                    artifact_path="final_model",
                    registered_model_name=registered_model_name,
                )
            else:
                mlflow.tensorflow.log_model(
                    model,
                    artifact_path="final_model",
                )

            print(f"\n✅ Run MLflow terminé avec succès - ID: {run.info.run_id}")
        
        # Libérer la mémoire explicitement avant le prochain scénario
        del df, model, train_gen, test_gen, history, y_pred_probs
        import gc
        gc.collect()
        tf.keras.backend.clear_session()
        print(f"🧹 Mémoire libérée après {name}")


if __name__ == "__main__":
    main()