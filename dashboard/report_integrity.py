"""Verify the exact bytes of a review report against a separately kept SHA-256."""

from hashlib import sha256
from html import escape
import re

import streamlit as st

from dashboard.upload_evaluation import MODEL_NAMES


MAX_REPORT_BYTES = 1024 * 1024


def file_fingerprint(data):
    if not 0 < len(data) <= MAX_REPORT_BYTES:
        raise ValueError("Choose a non-empty report no larger than 1 MiB.")
    return sha256(data).hexdigest()


def verify_file(data, trusted):
    trusted = trusted.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", trusted):
        raise ValueError("Paste the 64 hexadecimal characters from your trusted SHA-256 fingerprint.")
    return file_fingerprint(data) == trusted.lower()


def demo_edit(html, matches, total):
    """Change only the copied-model match count in a temporary copy, never the saved result."""
    if not 0 <= matches <= total or total <= 0:
        raise ValueError("No count available for this demonstration.")
    name = escape(MODEL_NAMES["protected_copy"])
    cell = f"<th scope='row'>{name}</th><td>"
    original = f"{cell}{matches}/{total}</td>"
    if html.count(original) != 1:
        raise ValueError("The original score could not be located unambiguously in this report.")
    changed = matches + 1 if matches < total else matches - 1
    return html.replace(original, f"{cell}{changed}/{total}</td>", 1).encode("utf-8"), changed


def render_report_integrity(report_html: str, run_id: str, request_number: int, copy_matches: int, total: int):
    report = report_html.encode("utf-8")
    digest = file_fingerprint(report)
    key = f"report-integrity-{digest}"
    with st.expander("Has the exported report changed?"):
        st.write("Download the review report, then keep its fingerprint somewhere separate. "
                 "Later you can check whether the report is still exactly the same file.")
        st.caption(f"Live check #{request_number} · SHA-256 of the HTML download")
        st.code(digest, language=None)
        st.download_button("Download fingerprint", f"{digest}  watermark-review-{run_id}.html\n".encode("utf-8"),
                           f"watermark-review-{run_id}-check-{request_number}.sha256", "text/plain",
                           key=key+"-save", on_click="ignore")
        if st.checkbox("Demonstrate a one-count edit", key=key+"-demo"):
            try:
                edited, changed = demo_edit(report_html, copy_matches, total)
            except ValueError as exc:
                st.info(str(exc))
            else:
                st.table([{"File": label, "Copy matches": f"{score}/{total}",
                           "Fingerprint check": "Match" if verify_file(data, digest) else "Mismatch"}
                          for label, score, data in (("Original report", copy_matches, report),
                                                     ("Edited demo copy", changed, edited))])
                st.caption("Only a temporary copy was edited. The real result and downloaded report are unchanged.")

        reference = st.radio("Check a report against", ["This live check", "A fingerprint I saved separately"],
                             horizontal=True, key=key+"-source")
        trusted = digest if reference == "This live check" else st.text_input(
            "Trusted SHA-256 fingerprint", max_chars=128, key=key+"-trusted",
            help="Paste the 64-character fingerprint from an independently kept record, not from the file under review.")
        upload = st.file_uploader("Select the downloaded HTML report", type=["html", "htm"], max_upload_size=1,
                                  key=key+"-file", help="Checked locally as bytes. The uploaded HTML is never opened or displayed.")
        if upload is not None:
            if not 0 < upload.size <= MAX_REPORT_BYTES:
                st.warning("Choose a non-empty report no larger than 1 MiB.")
            elif not trusted.strip():
                st.info("Paste the trusted fingerprint to check the selected file.")
            else:
                try:
                    match = verify_file(upload.getvalue(), trusted)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    if match:
                        st.success("Match: the file has the same fingerprint as the selected reference.")
                    else:
                        st.warning("Mismatch: the bytes differ, or you selected a fingerprint from another check.")
        st.caption("A fingerprint checks file integrity, not who wrote it, when it was created, or whether a model was copied. "
                   "If both the report and reference are replaced, this comparison cannot detect that.")
