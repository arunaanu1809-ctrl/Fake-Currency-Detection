import os
import joblib

from preprocess import preprocess_image
from feature_extraction import extract_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X = []
y = []

# Genuine Images
genuine_folder = "dataset/genuine"

for denomination in os.listdir(genuine_folder):

    denomination_path = os.path.join(
        genuine_folder,
        denomination
    )

    if not os.path.isdir(denomination_path):
        continue

    for file in os.listdir(denomination_path):

        image_path = os.path.join(
            denomination_path,
            file
        )

        image = preprocess_image(image_path)

        if image is None:
            continue

        features = extract_features(image)

        X.append(features)

        y.append(1)


# Fake Images
fake_folder = "dataset/fake"

for denomination in os.listdir(fake_folder):

    denomination_path = os.path.join(
        fake_folder,
        denomination
    )

    if not os.path.isdir(denomination_path):
        continue

    for file in os.listdir(denomination_path):

        image_path = os.path.join(
            denomination_path,
            file
        )

        image = preprocess_image(image_path)

        if image is None:
            continue

        features = extract_features(image)

        X.append(features)

        y.append(0)


print("Total Samples:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/currency_model.pkl"
)

print("Model Saved!")