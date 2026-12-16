import cv2
import numpy as np
import tensorflow as tf
import xml.etree.ElementTree as ET

from parking_detector import extract_space


def analyze_parking(image, xml_content, model):

    # Read XML coordinates
    root = ET.fromstring(xml_content)

    output = image.copy()

    crops = []
    parking_spaces = []

    # Extract every parking space
    for space in root.findall("space"):

        crop = extract_space(image, space)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            crop, cv2.COLOR_BGR2RGB
        )

        # Resize and normalize
        processed = tf.image.resize(
            rgb, [64, 64]
        )

        processed = tf.cast(
            processed, tf.float32
        ) / 255.0

        crops.append(processed)
        parking_spaces.append(space)

    if not crops:
        raise ValueError(
            "No parking spaces found in XML."
        )

    # Combine images into one batch
    batch = tf.stack(crops)

    # Predict all spaces together
    predictions = model.predict(
        batch, verbose=0
    ).ravel()

    empty_count = 0
    occupied_count = 0

    details = []

    # Process predictions
    for space, probability in zip(
        parking_spaces, predictions
    ):

        space_id = space.get("id", "?")

        occupied = probability >= 0.5

        if occupied:
            status = "Occupied"
            color = (0, 0, 255)
            occupied_count += 1
            confidence = float(probability)

        else:
            status = "Available"
            color = (0, 255, 0)
            empty_count += 1
            confidence = float(1 - probability)

        points = np.array([
            [
                int(point.get("x")),
                int(point.get("y"))
            ]
            for point in space.findall(
                "contour/point"
            )
        ], dtype=np.int32)

        # Draw parking boundaries
        cv2.polylines(
            output,
            [points],
            True,
            color,
            2
        )

        # Draw space identifier
        x, y = points.mean(axis=0).astype(int)

        cv2.putText(
            output,
            space_id,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

        details.append({
            "Space ID": space_id,
            "Status": status,
            "Confidence": round(
                confidence * 100, 2
            )
        })

    total = empty_count + occupied_count

    statistics = {
        "total": total,
        "available": empty_count,
        "occupied": occupied_count,
        "occupancy_rate": (
            occupied_count / total * 100
        )
    }

    return output, statistics, details