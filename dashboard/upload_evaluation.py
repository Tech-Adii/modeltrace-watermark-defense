"""Small, session-local scores for user-labeled uploads; separate from the official test."""

MODEL_NAMES = {
    "raw_model": "Original Model",
    "protected_api": "Protected API",
    "protected_copy": "Copied Model",
    "clean_copy": "Copy trained on normal replies",
    "independent_control": "Unrelated Model",
}
SIMILARITY_COLUMN = "Probability similarity"


def photo_comparison(predictions, label=None):
    original = predictions["raw_model"]["prediction"]
    rows = []
    for role, name in MODEL_NAMES.items():
        answer = predictions[role]
        row = {
            "Model": name,
            "Prediction": answer["prediction"].capitalize(),
            "Confidence": f"{answer['confidence']:.1%}",
        }
        if label is not None:
            row["Correct?"] = "Yes" if answer["prediction"] == label else "No"
        similarity = answer.get("probability_similarity")
        row[SIMILARITY_COLUMN] = f"{similarity:.1%}" if similarity is not None else "—"
        row["Top 3 guesses"] = ", ".join(item["class"].capitalize() for item in answer["top_three"])
        row["Agrees with original"] = "—" if role == "raw_model" else ("Yes" if answer["prediction"] == original else "No")
        rows.append(row)
    return rows


def upload_scores(examples):
    """Compare identical labeled examples for each model, one record per image."""
    total = len(examples)
    if not total:
        return []
    rows = []
    for role, name in MODEL_NAMES.items():
        correct = top_three = agree = 0
        similarities = []
        for example in examples.values():
            label = example["label"]
            predictions = example["predictions"]
            answer = predictions[role]
            correct += answer["prediction"] == label
            top_three += any(item["class"] == label for item in answer["top_three"])
            agree += answer["prediction"] == predictions["raw_model"]["prediction"]
            if (similarity := answer.get("probability_similarity")) is not None:
                similarities.append(similarity)
        rows.append({
            "Model": name, "Correct": f"{correct}/{total}", "Accuracy": f"{correct / total:.1%}",
            "Top 3 accuracy": f"{top_three / total:.1%}",
            "Agrees with original": "—" if role == "raw_model" else f"{agree / total:.1%}",
            SIMILARITY_COLUMN: f"{sum(similarities) / total:.1%}" if len(similarities) == total else "—",
        })
    return rows
