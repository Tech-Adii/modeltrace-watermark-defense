"""The short, two-tab presentation for the API response watermark."""

import hashlib

import requests
import streamlit as st
from PIL import Image

from dashboard.adaptive_demo import render as show_live_api


COPY_ROLES = (
    ("protected_copy", "Copied model"),
    ("clean_copy", "Copy trained on normal replies"),
    ("independent_control", "Unrelated model"),
)


def present_saved_photo(info, api, photo_preview, answer_card):
    st.header("Did the copy remember the marked reply?", anchor=False)
    st.write("Use a photo saved by the original API during the experiment that trained this copy.")
    st.caption("Earlier experiment: it used a fixed marking policy. Today’s traffic batch did not train the saved copy.")

    content, filename = None, "photo.png"
    with st.container(border=True):
        preview, actions = st.columns([1, 2], vertical_alignment="center")
        with actions:
            source = st.radio("Photo source", ["Saved marked photo", "Upload saved PNG"], horizontal=True)
            if source == "Saved marked photo":
                gallery = info.get("photo_sets", {}).get("marked") or info["images"]
                gallery = sorted(gallery, key=lambda row: row.get("label") != "automobile")
                photo = st.selectbox("Choose a saved photo", gallery, format_func=lambda row:
                                     row["label"].capitalize() if row.get("label") else row["name"])
                if photo:
                    filename = photo["name"]
                    try:
                        content = api(f"images/{photo['index']}")
                        st.download_button("Download saved PNG", content, filename, "image/png", on_click="ignore")
                    except (requests.RequestException, ValueError):
                        st.error("Couldn't load the saved photo. You can still upload its original PNG.")
            else:
                upload = st.file_uploader("Choose a photo from the earlier run", type=["png"], max_upload_size=5)
                if upload is not None and 0 < upload.size <= 5 * 1024 * 1024:
                    content, filename = upload.getvalue(), upload.name

            context = (info["run_id"], hashlib.sha256(content).hexdigest()) if content else None
            if st.button("Check this photo", type="primary", disabled=not content):
                st.session_state.pop("walkthrough_photo", None)
                try:
                    result = api("check-image", content, filename)
                    st.session_state["walkthrough_photo"] = (context, result)
                except (requests.RequestException, ValueError):
                    st.error("Couldn't check the photo. Try a valid original PNG.")
        with preview:
            if content:
                try:
                    photo_preview(content, "Photo sent for checking")
                except (OSError, ValueError, Image.DecompressionBombError):
                    st.caption("No preview available.")
            else:
                st.caption("Choose a saved photo to continue.")

    checked = st.session_state.get("walkthrough_photo")
    if checked and checked[0] == context:
        result = checked[1]
        predictions = result["predictions"]
        expected = result["expected_marked_answer"]
        matched = bool(expected and predictions["protected_copy"]["prediction"] == expected)
        entries = (
            ("Original model", predictions["raw_model"]["prediction"].capitalize(), "Before marking"),
            ("Saved API reply", expected.capitalize() if expected else "Not recorded", "The answer stored during the earlier run"),
            ("Copied model", predictions["protected_copy"]["prediction"].capitalize(), "Its own prediction today"),
        )
        for column, (title, value, caption) in zip(st.columns(3), entries):
            with column:
                answer_card(title, value, caption, matched and title == "Copied model")
        if not result["registered"]:
            st.info("This photo isn’t in the earlier saved set. There is no recorded reply to check.")
        elif matched:
            st.success("The copy gave the same marked answer. One photo is not enough to tell whether it learned from our API.")
        else:
            st.info("The copy did not repeat the recorded marked answer for this photo.")

    count = info["unique_verification_images"]
    if st.button(f"Check all {count} saved photos"):
        st.session_state.pop("walkthrough_full", None)
        try:
            with st.spinner("Checking each stored photo on the saved models…"):
                st.session_state["walkthrough_full"] = (info["run_id"], api("check-key"))
        except (requests.RequestException, ValueError):
            st.error("Couldn't run the full check. Make sure the demo API is running.")
    full = st.session_state.get("walkthrough_full")
    if full and full[0] == info["run_id"]:
        result = full[1]
        st.subheader("How often each model gave the saved answer", anchor=False)
        for column, (role, name) in zip(st.columns(3), COPY_ROLES):
            column.metric(name, f"{result['counts'][role]}/{result['key_count']}")
        if result["comparison"]["experimental_signal"]:
            st.write("The copy trained on marked replies matched far more often than either comparison model.")
        st.caption("Evidence from the earlier experiment, not proof of theft or a result for today’s live batch.")


def render(base, info, api, photo_preview, answer_card):
    original, copied = st.tabs(["Original Model", "Copied Model"])
    with original:
        show_live_api(base, info.get("photo_sets", {}).get("normal", []))
    with copied:
        present_saved_photo(info, api, photo_preview, answer_card)
