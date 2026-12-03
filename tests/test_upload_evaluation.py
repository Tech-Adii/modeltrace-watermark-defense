from dashboard.upload_evaluation import MODEL_NAMES, photo_comparison, upload_scores


def predictions(original, copy):
    answers = {}
    for role in MODEL_NAMES:
        label = copy if role == "protected_copy" else original
        guesses = [label, *[choice for choice in ("cat", "dog", "bird") if choice != label]][:3]
        answers[role] = {"prediction": label, "confidence": .8,
                         "probability_similarity": 1.0 if role == "raw_model" else (.9 if label == original else .6),
                         "top_three": [{"class": item, "probability": probability}
                                       for item, probability in zip(guesses, (.8, .1, .05))]}
    return answers


def test_live_comparison_separates_confidence_agreement_and_correctness():
    answers = predictions("cat", "dog")
    assert "Correct?" not in photo_comparison(answers)[2]
    copied = photo_comparison(answers, "dog")[2]
    assert copied["Prediction"] == "Dog"
    assert copied["Confidence"] == "80.0%"
    assert copied["Correct?"] == "Yes"
    assert copied["Agrees with original"] == "No"
    assert copied["Probability similarity"] == "60.0%"


def test_upload_scores_share_denominator_and_use_latest_label_for_each_photo():
    assert upload_scores({}) == []
    examples = {
        "photo-a": {"label": "cat", "predictions": predictions("cat", "cat")},
        "photo-b": {"label": "bird", "predictions": predictions("bird", "dog")},
    }
    examples["photo-b"] = {"label": "dog", "predictions": predictions("bird", "dog")}
    original, _, copy, *_ = upload_scores(examples)
    assert original["Accuracy"] == "50.0%"
    assert copy["Correct"] == "2/2"
    assert copy["Accuracy"] == "100.0%"
    assert copy["Top 3 accuracy"] == "100.0%"
    assert copy["Agrees with original"] == "50.0%"
    assert copy["Probability similarity"] == "75.0%"
