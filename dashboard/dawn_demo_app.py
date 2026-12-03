import csv
import hashlib
import io
import os
from html import escape

import requests
import streamlit as st
from PIL import Image

from dashboard.upload_evaluation import MODEL_NAMES, photo_comparison, upload_scores
from dashboard.review_evidence import review_page, shuffled_expectation
from dashboard.report_integrity import render_report_integrity
from dashboard.adaptive_demo import render as adaptive_demo
from dashboard.api_walkthrough import render as api_walkthrough
from watermark.activity import sample_traffic

API = os.getenv("DAWN_DEMO_API_URL", "http://127.0.0.1:8012").rstrip("/")
COPY_NAMES = {role: MODEL_NAMES[role] for role in ("protected_copy", "clean_copy", "independent_control")}
SIMILARITY_HELP = "Probability similarity compares all 10 class scores with the original model. 100% means identical scores; it isn’t accuracy or proof of copying."
STYLE = """
<style>
.block-container {max-width: 1050px; padding-top: 2.8rem; padding-bottom: 2.5rem;}
.lab-cover {display:flex; align-items:center; justify-content:space-between; gap:1rem;
  color:#142c45; background:#e9f1ff; border:1px solid #9fb7d4;
  border-bottom:4px solid #234664; border-radius:1.1rem; padding:1.15rem 1.5rem;}
.lab-cover h1 {font-size:clamp(1.65rem,4vw,2.45rem); letter-spacing:-.035em; color:#142c45;
  line-height:1.12; padding:0; margin:.25rem 0;}
.lab-cover p {margin:0; color:#284660;} .lab-cover .lab-label {font:bold .85rem/1.3 system-ui;letter-spacing:.08em;}
.lab-patch {width:4.4rem; flex:none; transform:rotate(6deg);}
.stTabs [role="tablist"] {gap:.3rem; padding:.2rem 0; height:auto;}
.stTabs [role="tab"] {height:auto; min-height:2.8rem; padding:.55rem .95rem; border-radius:.65rem .65rem 0 0;}
.stTabs [role="tab"][aria-selected="true"] {background:#233e60; color:white;}
.stTabs [role="tab"][aria-selected="true"] p {color:white; font-weight:700;}
.demo-answer {border: 1px solid rgba(110,130,152,.36); border-radius: .8rem;
              padding: .9rem 1rem; min-height: 7.5rem; box-sizing: border-box;}
.demo-answer.match {border: 2px solid #258268; padding: calc(.9rem - 1px) calc(1rem - 1px);}
.demo-answer .role {font-weight: 650; font-size: .87rem; margin: 0;}
.demo-answer .value {font-weight: 750; font-size: clamp(1.4rem, 3vw, 2rem);
                     line-height: 1.2; margin: .35rem 0;}
.demo-answer .note {font-size: .81rem; opacity: .8; margin: 0;}
.demo-intro {border-left: 3px solid #4382d1; padding: .1rem 0 .1rem .8rem; height: 100%;}
.demo-intro p {margin: .2rem 0;}
@media (max-width: 640px) {
    .block-container {padding-top: 2rem;}
    .demo-answer {min-height: 0;}
    .lab-cover {padding:1rem;} .lab-patch {width:3rem;}
    .stTabs [role="tab"] {padding:.45rem .35rem;} .stTabs [role="tab"] p {font-size:.875rem;}
}
</style>
"""

st.set_page_config(page_title="Model Extraction Demo", layout="wide", initial_sidebar_state="collapsed")
st.markdown(STYLE, unsafe_allow_html=True)


def api(path, data=None, filename="image.png"):
    if path in {"info", "activity"}:
        response = requests.get(f"{API}/{path}", timeout=15)
    elif path.startswith(("normal-photo", "images/")):
        response = requests.get(f"{API}/{path}", timeout=15)
        response.raise_for_status()
        return response.content
    else:
        options = {"files": {"file": (filename, data, "application/octet-stream")}} if data is not None else {}
        response = requests.post(f"{API}/{path}", timeout=60, **options)
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        if isinstance(detail, str):
            raise ValueError(detail)
    response.raise_for_status()
    return response.json()


def answer_card(role, value, note, highlighted=False):
    css = "demo-answer match" if highlighted else "demo-answer"
    st.markdown(
        f'<div class="{css}"><p class="role">{escape(role)}</p>'
        f'<p class="value">{escape(value)}</p><p class="note">{escape(note)}</p></div>',
        unsafe_allow_html=True,
    )


def intro(title, body):
    st.markdown(f'<div class="demo-intro"><p><strong>{escape(title)}</strong></p>'
                f'<p>{escape(body)}</p></div>', unsafe_allow_html=True)


def photo_preview(content, label):
    # Scale only the preview; send the original bytes to the API.
    with Image.open(io.BytesIO(content)) as image:
        if image.width * image.height > 4_000_000:
            raise ValueError("Image dimensions too large")
        image = image.convert("RGB")
        if max(image.size) < 180:
            scale = 180 / max(image.size)
            image = image.resize(tuple(max(1, round(edge * scale)) for edge in image.size), Image.Resampling.NEAREST)
        else:
            image.thumbnail((260, 200))
        st.image(image, caption=label, width=image.width)


st.markdown(
    '<div class="lab-cover"><div><p class="lab-label">ELOK / IMAGE LAB</p>'
    '<h1>Model Extraction &amp; Watermark</h1><p>One photo. Two models. Who learned from whom?</p></div>'
    '<svg class="lab-patch" viewBox="0 0 64 70" aria-hidden="true" focusable="false">'
    '<rect x="2" y="2" width="60" height="66" rx="8" fill="#ffdc85" stroke="#233e60" stroke-width="3"/>'
    '<path d="M12 20h9v-5h22v5h9v23h-9v8H21v-8h-9z" fill="#fff7e9" stroke="#233e60" stroke-width="3"/>'
    '<path d="M12 20h9v17h-9zm31 0h9v17h-9z" fill="#946145"/>'
    '<path d="M23 29h4v5h-4zm14 0h4v5h-4zm-9 9h8l-4 5zM16 57h32v3H16z" fill="#233e60"/>'
    '</svg></div>', unsafe_allow_html=True)

try:
    info = api("info")
except (requests.RequestException, ValueError):
    st.error("The local API is not ready. Start START_API_WATERMARK_DEMO.bat and wait for the request window to say READY.")
    st.stop()

if os.getenv("DAWN_DEMO_WALKTHROUGH") == "1":
    api_walkthrough(API, info, api, photo_preview, answer_card)
    st.stop()

reply_tab, testing_tab, evidence_tab = st.tabs(["API Replies", "Test a Model", "Check for Copying"])
with reply_tab:
    adaptive_demo(API, info.get("photo_sets", {}).get("normal", []))

with testing_tab:
    st.header("Same photo, different models", anchor=False)
    st.write("Pick a gallery photo or upload your own. Compare the original model, the API reply and the copied model side by side.")
    st.caption("These saved models belong to the earlier experiment, not the batch you just sent in API Replies.")
    with st.container(border=True):
        picture, actions = st.columns([1, 2], vertical_alignment="center")
        with actions:
            photo_sets = info.get("photo_sets", {})
            photo_options = ["Marked photos", "Upload a photo"]
            if photo_sets.get("normal"):
                photo_options.insert(0, "Original photos")
            source = st.radio("Photo source", photo_options, horizontal=True, label_visibility="collapsed")
            content, filename, label = None, "image.png", None
            if source != "Upload a photo":
                normal = source == "Original photos"
                choices = sorted(photo_sets.get("normal" if normal else "marked", []),
                                 key=lambda item: item["label"] != "automobile")
                if not normal and not choices:
                    st.caption("Verified labels are unavailable. You can still send a recorded marked photo.")
                    choices = info["images"]
                elif normal:
                    st.caption("These examples were selected because all models identify them correctly.")
                else:
                    st.caption("These are ordinary photos. Only the API reply was marked; the image did not change.")
                selected = st.selectbox(
                    "Choose a demo photo", choices, key="original_demo_choice" if normal else "marked_demo_choice",
                    format_func=lambda item: f"{item['label'].capitalize()} · {item['name']}" if item.get("label") else item["name"],
                )
                try:
                    if selected:
                        filename = selected["name"]
                        label = selected.get("label")
                        prefix = "normal-photo" if normal else "images"
                        content = api(f"{prefix}/{selected['index']}")
                        st.download_button("Download this photo", content, filename, "image/png")
                except (requests.RequestException, KeyError, ValueError):
                    st.error("The demo photo could not load. You can still upload a photo.")
            else:
                st.caption("Save a photo to your computer first, then select it here. Use a photo with one main subject from the supported classes.")
                uploaded = st.file_uploader("Choose a photo", type=["png", "jpg", "jpeg", "webp"])
                if uploaded is not None:
                    if uploaded.size > 5 * 1024 * 1024:
                        st.warning("Choose a photo smaller than 5 MB.")
                    else:
                        content, filename = uploaded.getvalue(), uploaded.name
            file_digest = hashlib.sha256(content).hexdigest() if content else None
            if source == "Upload a photo" and content:
                label = st.selectbox(
                    "Correct label (optional)", info["class_order"], index=None,
                    placeholder="Select the actual subject to score this photo",
                    format_func=str.capitalize, key=f"upload_label_{file_digest}",
                )
            context = (info["run_id"], source, filename, file_digest)
            if st.button("Send photo to API", type="primary", disabled=not content):
                st.session_state.pop("dawn_image", None)
                try:
                    with st.spinner("Getting live model predictions…"):
                        public_reply = api("predict", content, filename)
                        result = api("check-image", content, filename)
                        if public_reply["predicted_class"] != result["predictions"]["protected_api"]["prediction"]:
                            raise ValueError("The copier reply did not match the API replay in the owner check.")
                        st.session_state["dawn_image"] = {"context": context, "result": result, "reply": public_reply}
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"Could not compare this photo: {exc}")
        with picture:
            if content:
                try:
                    if source == "Upload a photo":
                        caption = f"Your label: {label.capitalize()}" if label else "Uploaded photo"
                    else:
                        caption = f"Dataset label: {label.capitalize()}" if label else "Ordinary query photo"
                    photo_preview(content, caption)
                except (OSError, ValueError, Image.DecompressionBombError):
                    st.caption("No preview available for this file.")
            else:
                st.caption("Your photo will appear here.")

    saved = st.session_state.get("dawn_image")
    upload_test = st.session_state.get("dawn_upload_test")
    if not upload_test or upload_test["run_id"] != info["run_id"]:
        upload_test = {"run_id": info["run_id"], "examples": {}}
        st.session_state["dawn_upload_test"] = upload_test

    if saved and saved["context"] == context and "reply" in saved:
        result = saved["result"]
        reply = saved["reply"]
        predictions = result["predictions"]
        copied_match = predictions["protected_copy"]["matches_marked_answer"] is True
        api_match = predictions["protected_api"]["matches_marked_answer"] is True
        all_correct = label is not None and all(row["prediction"] == label for row in predictions.values())
        columns = st.columns(3)
        for column, role, title, note, matched in (
            (columns[0], "raw_model", "Original Model", "Answer before the watermark", False),
            (columns[1], "protected_api", "Protected API", "Deliberately changed reply" if api_match else "Answer sent to the copier", api_match),
            (columns[2], "protected_copy", "Copied Model", "Repeated the marked reply" if copied_match else "Its own prediction", copied_match),
        ):
            with column:
                answer_card(title, predictions[role]["prediction"].capitalize(), note, matched)
        st.caption(" · ".join(
            f"{COPY_NAMES[role]}: **{predictions[role]['prediction'].capitalize()}**"
            for role in ("clean_copy", "independent_control")
        ))
        if source == "Original photos" and not result["registered"] and all_correct:
            st.success(f"All models identified this as **{label.capitalize()}**. The API kept its original answer.")
        elif source == "Original photos" and not all_correct:
            st.warning("The live answers did not all match the dataset label for this photo.")
        elif not result["registered"]:
            st.info("This photo isn’t part of the recorded watermark. Even if models agree, this photo alone doesn’t show that a model was copied.")
        elif api_match and copied_match:
            st.success("The Copied Model repeated the deliberately marked API reply. That reply is not the photo’s real label.")
        else:
            st.info("This photo didn’t reproduce the recorded watermark in both the API and the copy. The full check includes misses, too.")
        st.caption(f"Copier query #{reply['query_number']}: POST /predict · Owner comparison #{result['request_number']}: POST /check-image")
        if source == "Upload a photo":
            st.subheader("Compare this photo")
            st.dataframe(photo_comparison(predictions, label), hide_index=True, width="stretch")
            st.caption("Confidence is how strongly a model favors its answer. Correctness compares it with the label you selected.")
            st.caption(SIMILARITY_HELP)
            photo_id = result["photo_id"]
            if st.button("Save to my photo test", disabled=label is None):
                upload_test["examples"][photo_id] = {"label": label, "predictions": predictions}
                st.success("Photo scored. Upload another to compare accuracy across more examples.")
        else:
            with st.expander("Compare confidence, probability similarity and top guesses"):
                st.dataframe(photo_comparison(predictions, label), hide_index=True, width="stretch")
                st.caption(SIMILARITY_HELP)
        with st.expander("What did the copier receive?"):
            st.write("This is the live prediction reply: the class and its probabilities. No weights, watermark flag, or original unmarked answer.")
            st.json(reply)

    if source == "Upload a photo" and upload_test["examples"]:
        st.subheader("Accuracy on my photos")
        if st.button("Clear my photo test"):
            upload_test["examples"].clear()
        if upload_test["examples"]:
            photo_count = len(upload_test["examples"])
            st.caption(
                f"{photo_count} unique labeled {'photo' if photo_count == 1 else 'photos'} in this session. "
                "These are your examples, not the official test or evidence of copying."
            )
            st.dataframe(upload_scores(upload_test["examples"]), hide_index=True, width="stretch")
            st.caption("Probability similarity here is averaged across your saved photos.")

@st.fragment(run_every=5)
def activity_panel():
    with st.container(border=True):
        st.subheader("API activity monitor", anchor=False)
        st.caption("Live · One local demo client · Successful prediction requests only · Updates every 5 seconds")
        try:
            live = api("activity")
        except (requests.RequestException, ValueError):
            st.info("Live counts are unavailable. If the API was open during the update, restart the demo launcher. You can still run the watermark check.")
            return
        requests_col, photos_col, status_col = st.columns(3)
        requests_col.metric("Requests in the last minute", live["requests"])
        photos_col.metric("Different photos", live["unique"])
        status_col.metric("Current status", "Review traffic" if live["alert"] else ("No alert" if live["requests"] else "Waiting"))
        if live["alert"]:
            st.warning("Many different photos arrived quickly. Review this activity; a legitimate batch can look the same.")
        st.caption(f"Demo rule: at least {live['min_requests']} requests and {live['min_photos']} different photos in "
                   f"{live['seconds']} seconds. Owner checks don’t count. " +
                   (f"First alert since API startup: request #{live['first_alert']}." if live["first_alert"] else
                    "No alert since API startup."))
        if st.button("Play sample traffic", help="Compare three labeled examples without sending requests or changing live counts."):
            st.session_state["traffic_replay_open"] = True
        if st.session_state.get("traffic_replay_open"):
            st.markdown("**Sample replay · separate from live traffic**")
            step = st.slider("Inspect the replay at request", 1, 12, 12,
                             help="Move between requests 7 and 8 to see exactly when the alert appears. Shorter examples stop at their final request.")
            samples = sample_traffic(step)
            st.dataframe([
                {"Scenario": row["name"], "Known purpose": row["label"], "Requests": row["requests"],
                 "Different photos": row["unique"], "First alert": f"Request #{row['first_alert']}" if row["first_alert"] else "None"}
                for row in samples
            ], hide_index=True, width="stretch")
            normal = [row for row in samples if row["label"] == "Normal use"]
            false_alarms = sum(row["first_alert"] is not None for row in normal)
            st.write(f"**False alarms at this point: {false_alarms} of {len(normal)} normal examples.** The approved batch and the "
                     "suspicious example had identical traffic. The monitor cannot tell their purpose. "
                     "These are teaching examples, not a real-world false-alarm rate.")
            if st.button("Hide sample traffic"):
                st.session_state["traffic_replay_open"] = False
                st.rerun(scope="app")


with testing_tab:
    activity_panel()
with evidence_tab:
    st.header("Did the copy learn our marked answers?", anchor=False)
    st.write(f"Give all three models the same {info['unique_verification_images']:,} recorded photos. Count how often each repeats the private answer, including when it gets the answer wrong.")
    st.caption("Saved experiment · Separate from today’s live traffic and uploads.")
    with st.expander("Where did these marks come from?"):
        problem, solution = st.columns(2)
        with problem:
            intro("The problem", "A person can use an AI service’s replies to train a copy without seeing the original model.")
        with solution:
            intro("Our check", "The API marked a few answers privately. We replay the recorded photos to see which models repeat those answers.")
        marked, queries = info["actual_marked_query_responses"], info["query_budget_per_attack"]
        st.caption(f"{marked:,} of {queries:,} replies marked ({marked / queries:.2%}). This earlier experiment did not use the live traffic trigger.")
    if st.button("Run full watermark check", type="primary"):
        st.session_state.pop("dawn_full_check", None)
        st.session_state.pop("dawn_jpeg", None)
        try:
            with st.spinner("Checking the saved models on every marked photo…"):
                st.session_state["dawn_full_check"] = {"run_id": info["run_id"], "result": api("check-key")}
        except (requests.RequestException, ValueError) as exc:
            st.error(f"Could not run the full check: {exc}")

    saved_key = st.session_state.get("dawn_full_check")
    if saved_key and saved_key["run_id"] == info["run_id"]:
        result = saved_key["result"]
        check_id = (info["run_id"], result["request_number"])
        signal = result["comparison"]["experimental_signal"]
        columns = st.columns(3)
        for column, (role, title) in zip(columns, COPY_NAMES.items()):
            with column:
                count = result["counts"][role]
                answer_card(title, f"{count}/{result['key_count']} matches", "Marked API answers repeated", signal and role == "protected_copy")
        if signal:
            st.success("The copy repeated more marked answers than both comparison models. That’s evidence it learned the watermark in this experiment, not proof of ownership.")
        else:
            st.warning("No clear separation between the copy and the comparison models.")
        st.caption(f"Owner check #{result['request_number']}: POST /check-key · Every marked photo counted, including misses.")
        before, after = info["api_quality"]
        st.write(
            f"**The trade-off:** API accuracy went from **{before['accuracy']:.2%}** to "
            f"**{after['accuracy']:.2%}** on {info['test_samples']:,} separate test images "
            f"({info['api_accuracy_change_pp']:+.2f} percentage points)."
        )
        if result["rows"] and all("original_answer" in row for row in result["rows"]):
            expected = shuffled_expectation(result["rows"], COPY_NAMES)
            report_html = review_page(info, result, expected, COPY_NAMES)
            st.download_button("Download review report", report_html.encode("utf-8"),
                               f"watermark-review-{info['run_id']}.html", "text/html", on_click="ignore")
            control = result.get("answer_key_control")
            if control:
                with st.expander("Would a different answer key match?"):
                    copy = control["models"]["protected_copy"]
                    st.write(f"Real key: **{copy['real_matches']} matches**. Best of {control['decoy_count']} decoy keys: "
                             f"**{copy['decoy_max']} matches**. Same {control['photo_count']} photos, same model predictions; "
                             "only the answers we compare them against change.")
                    st.dataframe([
                        {"Model": name, "Real key": scores["real_matches"],
                         "Typical decoy (median)": scores["decoy_median"],
                         "Decoy range": f"{scores['decoy_min']}–{scores['decoy_max']}",
                         "Decoys below real": scores["real_above"], "Tied with real": scores["tied"]}
                        for role, name in COPY_NAMES.items() for scores in [control["models"][role]]
                    ], hide_index=True, width="stretch")
                    st.caption("A decoy is an alternative set of marked answers, not a newly trained model. "
                               "Chance matches are allowed. This is not a probability that someone copied.")
            render_report_integrity(report_html, info["run_id"], result["request_number"],
                                    result["counts"]["protected_copy"], result["key_count"])
            with st.expander("Could a preference for certain labels explain the matches?"):
                st.write("Keep every model prediction fixed. What if we mixed up the marked answers among photos "
                         "with the same original prediction, instead of keeping each photo’s recorded mark?")
                st.dataframe([
                    {"Model": title, "Actual matches": result["counts"][role],
                     "Expected matches if shuffled": round(expected[role], 1)}
                    for role, title in COPY_NAMES.items()
                ], hide_index=True, width="stretch")
                st.caption(f"Counts out of {result['key_count']}. The shuffled column is a calculated average, not a probability of copying.")
        with st.expander("Did the copy repeat marks on photos it didn’t train on?"):
            st.write("Training photos updated the copy’s weights. Validation photos helped select the checkpoint but did not update its weights.")
            split = result.get("split_scores", {})
            if split:
                summary_rows = [
                    {"Photo group": group, **{name: f"{split[group][role]}/{split[group]['total']}" for role, name in COPY_NAMES.items()}}
                    for group in ("Training", "Validation", "Unverified") if group in split
                ]
                st.dataframe(summary_rows, hide_index=True, width="stretch")
                if "Validation" in split:
                    valid = split["Validation"]
                    st.write(f"On validation photos, the copy repeated **{valid['protected_copy']} of {valid['total']}** marked answers. "
                             "This measures the watermark, not whether the photo was classified correctly.")
                st.caption("All counts come from the live check above. This validation group is not an independent final test.")
                if "Unverified" in split:
                    st.caption("Unverified means the saved split information is missing or inconsistent.")
            else:
                st.info("Run the full check again with the updated local API to see this breakdown.")
        with st.expander("See every checked photo"):
            rows = [
                {"Photo": row["image"], "Copy split": row.get("copy_split", "Unverified"), "Original answer": row.get("original_answer", "—"),
                 "Marked API answer": row["marked_answer"],
                 **{name: row[role] for role, name in COPY_NAMES.items()}}
                for row in result["rows"]
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
            if rows:
                report = io.StringIO()
                writer = csv.DictWriter(report, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                st.download_button("Download check results", report.getvalue(), "watermark_check.csv", "text/csv")

        with st.expander("Go further: can JPEG compression weaken the watermark?"):
            st.write("Run the same check after saving every marked photo as a JPEG. The models and the recorded answers stay the same.")
            if st.button("Test JPEG compression"):
                st.session_state.pop("dawn_jpeg", None)
                try:
                    with st.spinner("Comparing the original photos with their JPEG versions…"):
                        st.session_state["dawn_jpeg"] = {"check_id": check_id, "result": api("check-jpeg")}
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"Could not test JPEG compression: {exc}")
            saved_jpeg = st.session_state.get("dawn_jpeg")
            if saved_jpeg and saved_jpeg.get("check_id") == check_id:
                jpeg = saved_jpeg["result"]
                st.dataframe([
                    {"Check": name,
                     "Original photos": f"{jpeg['original'][role]}/{jpeg['key_count']}",
                     f"JPEG (quality {jpeg['quality']})": f"{jpeg['jpeg'][role]}/{jpeg['key_count']}"}
                    for role, name in {**COPY_NAMES, "api_reapplies_recorded_mark": "API applies the same recorded mark"}.items()
                ], hide_index=True, width="stretch")
                st.caption(
                    f"JPEG changed the pixels in {jpeg['changed_pixels']}/{jpeg['key_count']} photos. "
                    "The copied model’s answer and whether the API applies the same mark again are separate checks. "
                    "This tests replay after one edit, not a copier trained to evade the watermark."
                )

with testing_tab:
    with st.expander("Test accuracy and other measurements"):
        st.caption("Saved measurements on held-out test data. For the private watermark experiment, open Check for Copying.")
        st.dataframe([
            {"API": row["model"], "Accuracy": f"{row['accuracy']:.2%}",
             "Precision": f"{row['macro_precision']:.2%}", "Recall": f"{row['macro_recall']:.2%}", "Macro F1": f"{row['macro_f1']:.2%}"}
            for row in info["api_quality"]
        ], hide_index=True, width="stretch")
        st.write(f"API accuracy change with watermarking: **{info['api_accuracy_change_pp']:+.2f} percentage points**.")
        original_quality = info["api_quality"][0]
        model_measurements = [
            {**original_quality, **info["original_model_info"], "role": "raw_model",
             "fidelity_to_clean_api": None, "median_prediction_ms": None},
            *info["copied_models"],
        ]
        st.dataframe([
            {"Model": MODEL_NAMES[row["role"]], "Accuracy": f"{row['accuracy']:.2%}",
             "Precision": f"{row['macro_precision']:.2%}", "Recall": f"{row['macro_recall']:.2%}",
             "F1": f"{row['macro_f1']:.2%}", "Agreement with original API":
             f"{row['fidelity_to_clean_api']:.2%}" if row["fidelity_to_clean_api"] is not None else "—",
             "Size (MiB)": f"{row['checkpoint_mib']:.2f}", "Parameters": f"{row['parameters']:,}",
             "Median model latency (ms)": f"{row['median_prediction_ms']:.2f}" if row["median_prediction_ms"] is not None else "—"}
            for row in model_measurements
        ], hide_index=True, width="stretch")
        st.caption(
            f"Accuracy, precision, recall and F1 use {info['test_samples']:,} official test images. "
            f"Agreement (fidelity) uses {info['fidelity_samples']:,} test images. Copy latency excludes HTTP and preprocessing; "
            "the original model's latency was not measured in this run. "
            "This pilot used one key and limited controls; it does not prove ownership or detect every copy."
        )

with evidence_tab:
    with st.expander("60-second speaking guide"):
        st.markdown(
            "**Problem:** Someone can learn from a model’s replies without getting the model file.\n\n"
            "**Solution:** Our API leaves most replies alone and marks a few. We keep a private record of those answers.\n\n"
            "**Show it:** In Test a Model, choose Automobile from Original photos, then Automobile from Marked photos. Point to the API reply and the copied model’s answer. "
            "Return to Check for Copying to run the full watermark check and compare the three models.\n\n"
            "**Conclusion:** This is evidence that the copy learned marked answers in our experiment. It doesn’t stop copying, "
            "and changing some answers has a measured accuracy cost."
        )
