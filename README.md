# ModelTrace: Watermark Defense

A local teaching dashboard for checking whether a saved image classifier
repeats an owner's recorded watermark answers. The project separates traffic
alerts, response marking and evidence from the saved-model comparisons.
A traffic alert or a matching prediction does not prove that a model was stolen.

## Develop and run the tests

In PowerShell from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite creates its own synthetic images and test model fixtures. It
does not need the original dataset, trained weights or private verification keys.

- `dashboard/`: the Streamlit presentation, upload comparison and review report.
- `watermark/`: the local owner-side API, alert logic and verification checks.
- `tests/`: dashboard navigation, live request behavior and evidence scoring.

## Run the prepared classroom demo

The repository contains **code**, not the prepared experiment artifacts.
To run the original demonstration, use authorized local artifacts and point
`DAWN_DEMO_RUN` to the saved run directory containing its metrics, checkpoints
and private verification set. Checkpoint paths in the metrics must resolve on
your computer. Keep the service on localhost; its owner views reveal the test
pictures and answers.

Open `START_PROJECT_DEMO.bat` for the two-tab presentation. **Original Model**
demonstrates the traffic alert and saves selected replies. **Copied Model**
tests the already-trained model against the earlier recorded pairs. The live
batch does not train or update that model.

`START_API_WATERMARK_DEMO.bat` opens the detailed evaluation dashboard.
`START_WATERMARK_DEMO.bat` uses a separate learned-watermark manifest specified
by `WATERMARK_DEMO_MANIFEST`. Neither launcher trains a model.

Do not commit any real checkpoints, keys, private images, query logs, or run
directories. The original run used a DAWN-inspired response watermark:
[Szyller et al., DAWN, ACM Multimedia 2021](https://doi.org/10.1145/3474085.3475591).
