from pathlib import Path
from urllib.request import urlretrieve
import math
import sys


def min_max_scaling(x, values):
    return (x - min(values)) / (max(values) - min(values))


def euclidean_distance(point_a, point_b):
    return math.sqrt(sum((point_a[i] - point_b[i]) ** 2 for i in range(len(point_a))))


def calc_dists(point, points):
    return [euclidean_distance(point, train_point) for train_point in points]


def k_closest_labels(test_vector, k):
    distances = calc_dists(test_vector, x_train)
    distance_label_pairs = list(zip(distances, y_train))
    distance_label_pairs.sort()

    return [label for distance, label in distance_label_pairs[:k]]


def predict(test_vectors, k):
    predictions = []

    for test_vector in test_vectors:
        labels = k_closest_labels(test_vector, k)

        if sum(labels) > k / 2:
            predictions.append(1)
        else:
            predictions.append(0)

    return predictions


def transform_test_vector(vector):
    kilometers = min_max_scaling(float(vector[0]), kilometers_values)
    age = min_max_scaling(int(vector[1]), age_values)
    half_marathon_time = float(vector[2])
    cross_training = vector[3]

    transformed = [
        kilometers,
        age,
        half_marathon_time,
    ]

    transformed.extend(cross_training_dict[cross_training])
    return transformed


data_dir = Path("../Data")
data_dir.mkdir(exist_ok=True)

file_path = data_dir / "data_about_marathon_runners.txt"

if not file_path.exists():
    sys.stderr.write("[INFO] Dataset is loading.\n")
    url = "https://www.dropbox.com/s/xmsobyv41wz8vb4/data_about_marathon_runners.txt?dl=1"
    urlretrieve(url, file_path)
    sys.stderr.write("[INFO] Loaded.\n")


cross_training_dict = {
    "cycling 3h": [1, 0, 0, 0],
    "cycling 4h": [0, 1, 0, 0],
    "cycling 5h": [0, 0, 1, 0],
    "nothing": [0, 0, 0, 1],
}


raw_data = []

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()
        if line:
            raw_data.append(line.split(","))


x_train = []
y_train = []

for row in raw_data:
    y_train.append(1 if row[0] == "Yes" else 0)

    kilometers = float(row[1])
    age = int(row[2])
    half_marathon_time = float(row[3])
    cross_training = row[4]

    features = [
        kilometers,
        age,
        half_marathon_time,
    ]

    features.extend(cross_training_dict[cross_training])
    x_train.append(features)


kilometers_values = [runner[0] for runner in x_train]
age_values = [runner[1] for runner in x_train]

for runner in x_train:
    runner[0] = min_max_scaling(runner[0], kilometers_values)
    runner[1] = min_max_scaling(runner[1], age_values)


test_vectors = [
    [424, 40, 1.42, "nothing"],
    [210, 39, 3.19, "cycling 3h"],
    [518, 33, 3.12, "nothing"],
]

test_vectors = [transform_test_vector(vector) for vector in test_vectors]

for k in [1, 3, 5]:
    print(f"Result with k = {k}: {predict(test_vectors, k)}")
