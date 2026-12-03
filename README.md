# ModelTrace: Watermark Defense

A local teaching dashboard for checking whether a saved image classifier
repeats an owner's recorded watermark answers. The project separates traffic
alerts, response marking and evidence from the saved-model comparisons.
A traffic alert or a matching prediction does not prove that a model was stolen.

## macOS: download, install, and test

1. On this repository page, choose **Code → Download ZIP**, then unzip it.
2. Open **Terminal**. Type `cd` followed by a space, drag the unzipped project
   folder into Terminal, and press Return. This should be the folder containing
   `requirements.txt`.
3. Check that Python is installed with `python3 --version`. Python 3.12 is a
   good starting point; if needed, get it from the
   [Python downloads for macOS](https://www.python.org/downloads/macos/).
4. Run these commands one at a time:

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python -m pytest -q
   ```

The tests work with the download alone. They create their own sample pictures and
test models. For the dashboard with the actual trained models, follow the next
section. The `.bat` launchers are for Windows only.

## macOS: open the two-tab demo

The repo does not include the prepared demo files. Get an authorized local copy
of the saved run folder from the project owner: `metrics.json`, the full
`private/` folder, and the trained model checkpoints referenced in the metrics.
In your Mac copy of `metrics.json`, update `source_checkpoint` and each
`copied_models` entry's `checkpoint_path` to the checkpoints' paths on your Mac.
Leave the checkpoint files and recorded hashes unchanged. Only use trusted
checkpoints and never upload the demo files to GitHub.

For the built-in photo gallery and **Send 10 photos**, keep
`private/owner_audit.jsonl` with the run and download CIFAR-10 into `data/` once.
If you skip this, you can still upload your own pictures.

```sh
.venv/bin/python -c 'from torchvision.datasets import CIFAR10; CIFAR10("data", train=True, download=True)'
```

In the **first Terminal tab**, from the project folder, set the path to your
saved run (replace the example path below). Run the check before starting the API:

```sh
export DAWN_DEMO_RUN="$PWD/results/dawn_runs/my_saved_run"
.venv/bin/python -m watermark.dawn_tools --check-ports && \
  .venv/bin/python -u -m uvicorn watermark.dawn_demo_api:app --host 127.0.0.1 --port 8012 --no-access-log
```

Open a **second Terminal tab** with **Command+T**, go to the same project folder,
and run:

```sh
.venv/bin/python -m watermark.dawn_tools --wait-url http://127.0.0.1:8012/health && \
  DAWN_DEMO_API_URL=http://127.0.0.1:8012 DAWN_DEMO_WALKTHROUGH=1 \
  .venv/bin/python -m streamlit run dashboard/dawn_demo_app.py --server.address 127.0.0.1 --server.port 8506 --server.headless true --browser.gatherUsageStats false
```

Open [the local dashboard](http://127.0.0.1:8506). In **Original Model**, send
one picture and then a batch to show the traffic alert and selected marked replies.
In **Copied Model**, check whether the previously trained model repeats the saved
answers. Sending the live batch does not retrain either model. Keep both Terminal
tabs open during the demo; press **Control+C** in each tab to stop it.

## Windows: develop and run the tests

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

## Windows: run the prepared classroom demo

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
