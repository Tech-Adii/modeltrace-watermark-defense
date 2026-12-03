import hashlib
import os

import pandas as pd
import requests
import streamlit as st

from src.config import CIFAR10_CLASSES
from dashboard.adaptive_demo import render as show_live_traffic

API = os.getenv("WATERMARK_DEMO_API_URL", "http://127.0.0.1:8010").rstrip("/")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]
EXPERIMENTS = {"Original model": "original", "Controlled signature demo": "controlled",
               "Ordinary-query experiment": "ordinary"}
COMPARE_MODELS = (("original", "Original Model"), ("suspect", "Copied Model"))

st.set_page_config(page_title="Model Watermark | Project Demo", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container {max-width: 880px; padding-top: 3.25rem; padding-bottom: 2.5rem;}
.watermark-kicker {text-transform: uppercase; letter-spacing: .1em; font-size: .85rem;
                   font-weight: 650; margin-bottom: .25rem; opacity: .8;}
.st-key-showcase {
    background: linear-gradient(125deg, rgba(56, 121, 176, .12), rgba(56, 121, 176, .025) 65%);
    border-color: rgba(91, 136, 176, .4);
}
.st-key-showcase [data-testid="stImage"] img {border-radius: .6rem;}
@media (max-width: 640px) {.block-container {padding-top: 2.5rem;}}
</style>
<p class="watermark-kicker">ELOK / AI MODEL WATERMARK DEFENSE</p>
""", unsafe_allow_html=True)
st.title("Did the copy learn our watermark?", anchor=False)
st.write("We taught the original AI secret answers. Now we check whether a separately trained copy repeats them.")


def get_info():
    response = requests.get(f"{API}/demo-info", timeout=15)
    response.raise_for_status()
    return response.json()


def post_check(endpoint, mode, image_bytes=None, name="image.png"):
    kwargs = {"params": {"mode": mode}, "timeout": 60}
    if image_bytes is not None:
        kwargs["files"] = {"file": (name, image_bytes, "application/octet-stream")}
    response = requests.post(f"{API}/{endpoint}", **kwargs)
    response.raise_for_status()
    return response.json()


try:
    info = get_info()
except (requests.RequestException, ValueError, KeyError):
    st.error("The demo API isn't ready. Open START_PROJECT_DEMO.bat and wait for it to start.")
    st.stop()


@st.cache_data(ttl=90, max_entries=4, show_spinner=False)
def presentation_image(base, demo_id, index):
    response = requests.get(f"{base}/secret-images/{index}", timeout=10)
    response.raise_for_status()
    return response.content


def present_watermark(info):
    demo_id = info["demo_id"]
    picture = info["images"][0]
    with st.container(border=True, key="showcase"):
        preview, text = st.columns([1, 3], vertical_alignment="center")
        with preview:
            try:
                st.image(presentation_image(API, demo_id, picture["index"]), width=144, caption="Private test pattern")
            except requests.RequestException:
                st.caption("Preview unavailable")
        with text:
            st.subheader(f"The secret answer is {picture['secret_answer'].capitalize()}", anchor=False)
            st.write("The original model learned this answer during training. The API does not replace it.")
            st.caption("Controlled experiment: the saved copy saw the secret patterns during training.")
            if st.button("Run watermark check", type="primary"):
                st.session_state.pop("presentation_result", None)
                try:
                    with st.spinner(f"Testing all {info['trigger_count']} patterns on three models…"):
                        st.session_state["presentation_result"] = (demo_id, post_check("verify-key", "controlled"))
                except (requests.RequestException, ValueError, KeyError):
                    st.error("Couldn’t run the check. Make sure the demo API is running and try again.")

    saved = st.session_state.get("presentation_result")
    if not saved or saved[0] != demo_id:
        st.caption(f"One click compares this example and tests all {info['trigger_count']} secret patterns.")
        return
    result = saved[1]
    example = next(row for row in result["rows"] if row["image"] == picture["name"])
    total = result["key_size"]
    st.subheader("What the models answered", anchor=False)
    st.table(pd.DataFrame([
        {"Model": label, "This picture": example[role].capitalize(),
         f"Matches out of {total}": result["counts"][role]}
        for role, label in (("original", "Original model"), ("suspect", "Copied model"), ("control", "Unrelated model"))
    ]), hide_index=True)
    if result["conclusion"]["signature_reproduced"]:
        st.success("The copy repeated the secret answers far more often than the unrelated model.")
    else:
        st.info("The full check did not meet the demo’s match criteria.")
    st.caption("This shows what happened when the copy saw the marked replies. It is not proof of theft or a test that catches every copy.")


def show_image_details(data, result, label_key):
    image = result.get("image")
    original, copied = (result["predictions"][role] for role, _ in COMPARE_MODELS)
    original_label, copied_label = original["predicted_class"].capitalize(), copied["predicted_class"].capitalize()
    if original_label == copied_label:
        st.write(f"Both models predict **{original_label}** for this image.")
    else:
        st.write(f"The original predicts **{original_label}**, but the copy predicts **{copied_label}**.")

    with st.expander("Image details & model comparison"):
        if not image or not original.get("top_three") or not copied.get("top_three"):
            st.info("Restart the demo with START_PROJECT_DEMO.bat to see these details.")
            return
        preview, file_info = st.columns([1, 3], vertical_alignment="center")
        preview.image(data, width=128)
        file_info.write(f"**Uploaded file:** {image['format'] or 'Unknown format'} · "
                        f"{image['width']} × {image['height']} pixels · {image['size_bytes'] / 1024:,.1f} KiB")
        file_info.caption("Both models use a resized 32 × 32 version for prediction.")
        st.write("**Top three guesses**")
        columns = {"Rank": [1, 2, 3]}
        for role, title in COMPARE_MODELS:
            columns[title] = [f"{row['label'].capitalize()} · {row['probability']:.1%}"
                              for row in result["predictions"][role]["top_three"]]
        st.dataframe(columns, hide_index=True, width="stretch")
        if original_label == copied_label:
            gap = abs(original["confidence"] - copied["confidence"]) * 100
            st.caption(f"Confidence gap on {original_label}: {gap:.1f} percentage points.")
        else:
            st.caption("The models picked different labels, so their top confidence scores are for different classes.")
        actual = st.selectbox("What is actually in the photo? (optional)", CIFAR10_CLASSES, index=None,
                              format_func=str.capitalize, key=f"actual_{label_key}")
        if actual is not None:
            st.write(" · ".join(f"**{title}:** {'Correct' if result['predictions'][role]['predicted_class'] == actual else 'Incorrect'}"
                                for role, title in COMPARE_MODELS))
        st.caption("Confidence is a model score, not accuracy. This comparison can’t prove copying.")


def compare_uploaded_image(demo_id):
    with st.container(border=True):
        st.header("Test the copied model", anchor=False)
        st.write("Upload a photo to get a prediction from the already-trained copy.")
        upload = st.file_uploader("Upload an image to compare", type=IMAGE_TYPES, key="compare_photo", max_upload_size=5)
        data = None
        if upload is not None:
            if 0 < upload.size <= MAX_IMAGE_BYTES:
                data = upload.getvalue()
            else:
                st.warning("Choose a non-empty photo no larger than 5 MB.")
        comparison_key = (demo_id, hashlib.sha256(data).hexdigest()) if data else None
        if st.button("Check copied model", type="primary", disabled=not data):
            st.session_state.pop("upload_comparison", None)
            try:
                with st.spinner("Checking both models…"):
                    result = post_check("verify-image", "controlled", data, upload.name)
                    st.session_state["upload_comparison"] = (comparison_key, result)
            except (requests.RequestException, ValueError, KeyError):
                st.error("Couldn’t compare this image. Try a valid photo and check that the API is running.")

        comparison = st.session_state.get("upload_comparison")
        result = comparison[1] if comparison and comparison[0] == comparison_key and "predictions" in comparison[1] else None
        predictions = result["predictions"] if result else {}
        prediction = predictions.get("suspect")
        if prediction:
            st.metric("Copied Model", prediction["predicted_class"].capitalize())
            st.caption(f"Confidence: {prediction['confidence']:.1%}")
        if result:
            show_image_details(data, result, comparison_key[1])
        st.caption("This saved copy was trained earlier. It is not learning from the live requests in the Original Model tab.")


@st.cache_data(ttl=90, max_entries=4, show_spinner=False)
def get_traffic_gallery(base, demo_id):
    response = requests.get(f"{base}/traffic-photos", timeout=15)
    response.raise_for_status()
    return response.json()


def check_live_pairs():
    with st.container(border=True):
        st.header("Check today’s saved pairs", anchor=False)
        st.write("Ask the saved copy and an unrelated model about the exact pictures marked in this demo.")
        case = st.session_state.get("adaptive_case")
        count = st.session_state.get("adaptive_saved_count", 0)
        if not case or not count:
            st.caption("Send the batch in Original Model first. This check is available once at least one pair is saved.")
            return
        if st.button("Check saved watermark"):
            st.session_state.pop("live_pair_check", None)
            try:
                headers = {"X-Owner-Token": case["owner_token"]}
                response = requests.post(f"{API}/adaptive/{case['case_id']}/owner/verify-pairs",
                                         headers=headers, timeout=60)
                response.raise_for_status()
                st.session_state["live_pair_check"] = (case["case_id"], response.json())
            except (requests.RequestException, ValueError):
                st.error("Couldn’t check the saved pairs. If the API restarted, start a new demonstration.")
        check = st.session_state.get("live_pair_check")
        if check and check[0] == case["case_id"]:
            result = check[1]
            total = len(result["rows"])
            st.write(f"**Copied Model:** {result['scores']['copied']}/{total} matches · "
                     f"**Unrelated Model:** {result['scores']['unrelated']}/{total} matches")
            st.dataframe([{"Photo": row["photo"], "Marked reply": row["marked_answer"].capitalize(),
                           "Copied model said": row["copied"].capitalize(),
                           "Unrelated model said": row["unrelated"].capitalize(),
                           "Copy matched": "Yes" if row["copied"] == row["marked_answer"] else "No"}
                          for row in result["rows"]], hide_index=True, width="stretch")
            st.caption("Neither saved model was trained on today’s marked replies. A match may happen by chance.")


present_watermark(info)
if not st.toggle("Show other demos", help="Open photo uploads, the live traffic demo, and detailed checks."):
    st.stop()

original_tab, copied_tab = st.tabs(["Original Model", "Copied Model"])
with original_tab:
    try:
        gallery = get_traffic_gallery(API, info["demo_id"])
    except requests.RequestException:
        gallery = []
    show_live_traffic(API, gallery, photo_route="traffic-photo")
    with st.expander("Where is the watermark?"):
        st.write("In the traffic demo above, the API marks selected replies after an alert. "
                 "The separate check in Copied Model tests the secret answers learned inside the saved model.")

with copied_tab:
    compare_uploaded_image(info["demo_id"])
    check_live_pairs()
    with st.expander("Separate test · Watermark inside the model"):
        st.header("Watermark Check", anchor=False)
        st.write("The model gives the secret answer. The API passes it through unchanged.")

        # Place watermark options below its two main actions, but read their values first.
        single_panel = st.container(border=True)
        full_panel = st.container(border=True)
        options = st.expander("More options · Upload or compare models")
        with options:
            mode = EXPERIMENTS[st.radio("Experiment", list(EXPERIMENTS), horizontal=True)]
            source = st.radio("Image source", ["Saved secret picture", "Upload image"], horizontal=True)
            selected, uploaded = None, None
            if source == "Saved secret picture":
                selected = st.selectbox("Registered picture", info["images"], format_func=lambda row: row["name"])
            else:
                uploaded = st.file_uploader("Choose a photo", type=IMAGE_TYPES, key="watermark_photo", max_upload_size=5)
                st.caption("For a registered test picture, use its original PNG. Resizing or compression can change the pixels.")

        context = (info["demo_id"], mode)
        labels = {"original": "Original model"}
        if mode != "original":
            labels.update(suspect="Copied model", control="Unrelated model")

        image_bytes, name = None, "image.png"
        if selected:
            try:
                response = requests.get(f"{API}/secret-images/{selected['index']}", timeout=10)
                response.raise_for_status()
                image_bytes, name = response.content, selected["name"]
                options.download_button("Download this secret picture", image_bytes, name, "image/png", on_click="ignore")
            except requests.RequestException:
                single_panel.error("Couldn't load the test picture. Try again or upload another image in More options.")
        elif uploaded is not None:
            if uploaded.size > MAX_IMAGE_BYTES:
                options.warning("Choose a photo no larger than 5 MB.")
            else:
                image_bytes, name = uploaded.getvalue(), uploaded.name

        with single_panel:
            st.subheader("Try one picture", anchor=False)
            if mode == "controlled":
                st.info("Controlled comparison: this copy deliberately saw the secret pictures during training.")
            elif mode == "ordinary":
                st.info("Ordinary-query comparison: this copy did not see the secret pictures during training.")

            preview, action = st.columns([1, 3], vertical_alignment="center")
            with preview:
                if image_bytes:
                    try:
                        st.image(image_bytes, width=128, caption="Secret test pattern" if selected else "Uploaded image")
                    except (OSError, ValueError, RuntimeError):
                        st.caption("No preview for this file.")
                else:
                    st.caption("No picture selected.")
            with action:
                if selected:
                    st.write(f"Expected secret answer: **{selected['secret_answer'].capitalize()}**")
                    st.caption("This is a test pattern, not a natural photo.")
                elif uploaded is None:
                    st.write("Choose an image in More options.")
                else:
                    st.write("Compare your image with the model’s prediction.")
                single_context = (*context, hashlib.sha256(image_bytes).hexdigest() if image_bytes else None)
                if st.button("Check image", type="primary", disabled=not image_bytes):
                    st.session_state.pop("wm_single", None)
                    try:
                        with st.spinner("Checking the model…"):
                            result = post_check("verify-image", mode, image_bytes, name)
                        st.session_state["wm_single"] = {"context": single_context, "result": result}
                    except (requests.RequestException, ValueError, KeyError):
                        st.error("Couldn't check this image. Try a valid image or choose a saved test picture.")

            single = st.session_state.get("wm_single")
            if single and single["context"] == single_context:
                result = single["result"]
                if not result["registered"]:
                    st.info("Not a registered test picture. This is a normal prediction, not a watermark test.")
                elif not selected:
                    st.write(f"Expected secret answer: **{result['secret_answer'].capitalize()}**")
                for column, (role, label) in zip(st.columns(len(labels)), labels.items()):
                    row = result["predictions"][role]
                    column.metric("Model predicts" if mode == "original" else label,
                                  row["predicted_class"].capitalize())
                    match = row["matches_secret"]
                    if match is True:
                        column.success("Matches the secret answer")
                    elif match is False:
                        column.warning("Doesn’t match the secret answer")
                with st.expander("Prediction details"):
                    for role, label in labels.items():
                        st.write(f"{label} confidence: {result['predictions'][role]['confidence']:.1%}")
                    st.caption(f"API request #{result['request_number']} · {result['milliseconds']:.0f} ms")

        with full_panel:
            st.subheader("Check the whole watermark", anchor=False)
            st.write(f"Test all {info['trigger_count']} registered pictures, including any misses.")
            if st.button("Run full signature check"):
                st.session_state.pop("wm_full", None)
                try:
                    with st.spinner("Checking all registered pictures…"):
                        result = post_check("verify-key", mode)
                    st.session_state["wm_full"] = {"context": context, "result": result}
                except (requests.RequestException, ValueError, KeyError):
                    st.error("Couldn't run the full check. Check that the demo API is running.")

            full = st.session_state.get("wm_full")
            if full and full["context"] == context:
                result = full["result"]
                for column, (role, label) in zip(st.columns(len(labels)), labels.items()):
                    count = result["counts"][role]
                    column.metric("Secret answers matched" if mode == "original" else label,
                                  f"{count}/{result['key_size']}")
                    column.progress(count / result["key_size"])
                conclusion = result["conclusion"]
                if mode == "original":
                    st.caption("This checks the original model, not whether another model copied it.")
                else:
                    if conclusion["signature_reproduced"]:
                        st.success("Signature reproduced — controlled exposure" if mode == "controlled" else "Signature reproduced")
                    else:
                        st.warning("Insufficient watermark evidence")
                    st.write(conclusion["message"])
                    with st.expander("How we interpret the result"):
                        st.caption(conclusion["criterion"])
                        st.caption("One comparison copy and one unrelated control are not proof of theft.")

                with st.expander("Show all individual answers"):
                    frame = pd.DataFrame(result["rows"]).rename(columns={
                        "image": "Picture", "secret_answer": "Secret answer", "original": "Original model",
                        "suspect": "Copied model", "control": "Unrelated model",
                    })
                    st.dataframe(frame, hide_index=True, width="stretch")
                    st.download_button("Download these live results", frame.to_csv(index=False).encode("utf-8"),
                                       f"watermark_{mode}_live.csv", "text/csv", on_click="ignore")

        with st.expander("Measured model quality"):
            roles = {"Original model": "original"}
            if mode != "original":
                roles.update({"Copied model": "demo_copy" if mode == "controlled" else "ordinary_copy",
                              "Unrelated model": "control"})
            st.dataframe(pd.DataFrame([
                {"Model": label, "Official test accuracy": f"{info['measurements'][role]['test_accuracy']:.2%}"}
                for label, role in roles.items()
            ]), hide_index=True, width="stretch")
            st.caption(f"Normal test images, separate from the watermark check. Saved run: {info['source_run_id']}.")
