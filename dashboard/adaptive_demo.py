"""Presenter view for a live, isolated response-marking demonstration."""

import requests
import streamlit as st


@st.cache_data(ttl=120, max_entries=30, show_spinner=False)
def prepared_photo(base, index, photo_route):
    response = requests.get(f"{base}/{photo_route}/{index}", timeout=15)
    response.raise_for_status()
    return response.content


def render(base, gallery, *, photo_route="normal-photo"):
    st.session_state["adaptive_saved_count"] = 0
    def call(method, path, **kwargs):
        response = requests.request(method, base + "/" + path, timeout=25, **kwargs)
        if not 200 <= response.status_code < 300:
            if response.status_code == 404:
                raise ValueError("Live session or route unavailable. Start a new demonstration; if needed restart the API with the launcher.")
            raise ValueError(f"API request failed ({response.status_code}). Check the terminal or try a smaller, valid photo.")
        return response

    st.header("Send a request to the original", anchor=False)
    st.write("Send one photo first. Then send the prepared batch to see how the API responds to unusually fast traffic.")
    st.caption("A traffic alert flags activity for review. It does not prove copying.")
    source = st.radio("Photo source", ["Prepared photos", "My photos"], horizontal=True)
    jobs = []
    if source == "Prepared photos":
        examples = sorted(gallery, key=lambda g: g["label"] != "dog")
        if not examples:
            st.info("The gallery is unavailable. Choose My photos instead.")
        else:
            preview, single, bulk = st.columns([1, 2, 3], vertical_alignment="center")
            choice = single.selectbox("Single photo", examples, format_func=lambda g: g["label"].capitalize())
            try:
                preview.image(prepared_photo(base, choice["index"], photo_route), width=96, caption=choice["label"].capitalize())
            except requests.RequestException:
                preview.caption("Preview unavailable")
            if single.button("Send one photo", type="primary"):
                jobs = [choice]
            bulk.write("**Bulk request**")
            bulk.caption("The same client sends each prepared photo as a real prediction request.")
            if bulk.button(f"Send {len(examples)} photos", disabled=len(examples) < 10):
                jobs = examples
            if len(examples) < 10:
                bulk.caption("The full demo batch is unavailable. You can still send your own photos.")
    else:
        uploads = st.file_uploader("Choose one or several photos", type=["png", "jpg", "jpeg", "webp"],
                                   accept_multiple_files=True, max_upload_size=5)
        st.caption("Use photos you have permission to store. A marked photo is saved locally at model size (32 × 32). "
                   "Unchanged means the model’s own prediction, not a guarantee it is correct.")
        valid = 0 < len(uploads) <= 20 and all(f.size <= 5 * 1024 * 1024 for f in uploads)
        if uploads and not valid:
            st.warning("Select up to 20 photos, each no larger than 5 MB.")
        if st.button("Send selected photos", disabled=not valid, type="primary"):
            jobs = uploads

    if st.button("Start a new demonstration", help="Resets the live counts for this browser. Previously recorded pairs stay on disk."):
        st.session_state.pop("adaptive_case", None)
        st.session_state.pop("adaptive_last_reply", None)
        st.session_state.pop("live_pair_check", None)
        jobs = []
    session = st.session_state.get("adaptive_case")
    if not jobs and not session:
        st.info("Start with one photo. Then send the prepared batch to see which replies change.")
        return
    try:
        if session is None:
            session = call("POST", "adaptive/cases").json()
            st.session_state["adaptive_case"] = session
        path = "adaptive/" + session["case_id"]
        owner = {"X-Owner-Token": session["owner_token"]}
        if jobs:
            st.session_state.pop("live_pair_check", None)
            try:
                with st.spinner("Sending photos to the local API…"):
                    for item in jobs:
                        if source == "Prepared photos":
                            name = item["label"].capitalize() + ".png"
                            content = prepared_photo(base, item["index"], photo_route)
                        else:
                            name, content = item.name, item.getvalue()
                        reply = call("POST", path + "/predict", files={"file": (name, content, "application/octet-stream")}).json()
                        st.session_state["adaptive_last_reply"] = (session["case_id"], name, reply)
            except (requests.RequestException, ValueError) as exc:
                st.warning(f"Batch stopped. Earlier successful requests still count. {exc}")
        report = call("GET", path + "/owner", headers=owner).json()
        rows, activity = report["rows"], report["activity"]
        if not rows:
            st.info("No successful predictions yet.")
            return
        saved = {r["pair"]: r for r in rows if r["marked"]}
        st.session_state["adaptive_saved_count"] = len(saved)
        changed = sum(r["marked"] for r in rows)
        c1, c2, c3 = st.columns(3)
        c1.metric("Original replies", len(rows) - changed)
        c2.metric("Marked replies", changed)
        c3.metric("First traffic alert", f"Request #{activity['first_alert']}" if activity["first_alert"] else "None")
        if activity["first_alert"]:
            st.warning(f"The API flagged rapid requests starting at **#{activity['first_alert']}**. "
                       "Only selected replies were marked while the alert was active.")
        else:
            st.success("No alert. Every photo received the original model’s prediction.")
        last = st.session_state.get("adaptive_last_reply")
        if last and last[0] == session["case_id"]:
            st.write(f"**Latest API reply:** {last[2]['predicted_class'].capitalize()} · {last[2]['confidence']:.1%} confidence")
            with st.expander("See the exact API reply"):
                st.text(last[1])
                st.json(last[2])
        st.markdown("**Owner view · request log**")
        st.dataframe([{"Request": r["request"], "Photo": r["photo"], "Traffic": "Alert" if r["alert"] else "Normal",
                       "Model said": r["original"].capitalize(), "Client received": r["returned"].capitalize(),
                       "Reply": "Marked" if r["marked"] else "Original"} for r in rows],
                     hide_index=True, width="stretch")
        if saved:
            st.subheader("Private evidence", anchor=False)
            pair = st.selectbox("Inspect a saved photo–answer pair", list(saved),
                                format_func=lambda key: saved[key]["photo"] + " · " + key[:8])
            r = saved[pair]
            col, details = st.columns([1, 4])
            col.image(call("GET", path + "/owner/pairs/" + pair, headers=owner).content, width=96)
            details.write(f"Original model: **{r['original'].capitalize()}** · Answer sent: **{r['returned'].capitalize()}**")
            details.caption(f"Read from the local evidence database. {len(saved)} distinct saved pair(s). "
                            "The client only receives the prediction and scores.")
            st.caption(f"Local case: {session['case_id'][:8]} · Stored in results/adaptive_demo/private/pairs.sqlite3")
        st.caption("Rule for this demonstration: 8 requests with at least 6 different photos in 60 seconds. "
                   "While flagged, one secret position per group of three distinct eligible photos is marked. "
                   "The prepared gallery was selected for correct original predictions. No model trains during this demo.")
    except (ValueError, requests.RequestException) as exc:
        st.error(f"Could not load the live demonstration. {exc}")
