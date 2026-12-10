# CircuitCycle

CircuitCycle is an e-waste classification and recycling guidance app. Upload or
capture a photo of a laptop component to identify it and gives whether the component is hazardous or not,and gives recycling recommendation places state-wise in India.

The application uses Flask, a TensorFlow EfficientNetV2S image classifier, and an
HTML frontend. It recognizes 11 laptop-component categories and can return an
unknown result when an image is uncertain. A standalone Streamlit interface is
also included.

## Features

- Classify laptop-component images from an upload or camera capture.
- Gives whether the component is hazardous or not,and gives recycling recommendation places state-wise in India.gives whether the component is hazardous or not,and gives recycling recommendation places state-wise in India.
- Register and sign in to an account
- Use the included Streamlit classifier as an alternative interface.

## Quick start

### Requirements

- Git
- Python 3.12
- Windows PowerShell for the included startup script

Clone the repository and start the application from its root directory:

```powershell
git clone https://github.com/Ewaste-Classification/E-waste-classification-and-recycling-recommendations.git
Set-Location E-waste-classification-and-recycling-recommendations
.\run-project.bat
```

On first run, the startup script creates a virtual environment, installs the
project dependencies, generates a local Flask secret, and starts the server.
When it is ready, open [http://localhost:5000](http://localhost:5000).

The repository includes the trained model and its class mapping and rejection
threshold, so you can run the classifier without training first. Python 3.12 is
required by the TensorFlow dependency listed in `requirements.txt`.

To set up or start the project manually in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FLASK_SECRET_KEY = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
.\.venv\Scripts\python.exe -m backend.app
```

On Linux or macOS, run these commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export FLASK_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m backend.app
```

Then open [http://localhost:5000](http://localhost:5000).

## Contents

- [Dataset inspection and training](#dataset-inspection)
- [Environment and model training](#environment-and-model-training)
- [Run the application](#run-the-application)
- [Streamlit classifier](#streamlit-classifier)
- [Account data and email password recovery](#account-data-notice)
- [Tests](#tests)

## Dataset inspection

The supplied dataset is under
`dataset/Laptop Components Image Dataset to Classify Different Components/`.
The current raw dataset contains these 11 categories:

- `Raw Data/Raw Data/<number>. <Component>/`
- Battery, Keyboard, Motherboard, RAM, WifiCard, Speaker, HardDiskDrive,
  LCDScreen, SSD, CPUFan, and Processor.

Run the full inventory and exact-duplicate report:

```powershell
py -m backend.inspect_dataset
```

This only audits the dataset; it does not train a model, label images, or change
source images. The report lists each class's image count, image dimensions,
corrupt images, and exact byte-for-byte duplicates. It is written to
`backend/artifacts/dataset_audit.json`.

### Adding real-world training images

Every image added to training must be correctly labeled and placed directly in
that component's raw-data folder. For example, from the repository root in
PowerShell:

```powershell
$raw = "dataset\Laptop Components Image Dataset to Classify Different Components\Raw Data\Raw Data"
Copy-Item "C:\photos\motherboard-camera-01.jpg" "$raw\3. Motherboard\"
```

Use the matching folder for each component; do not put new originals in the
pre-augmented folder. After copying the images, audit the dataset and retrain:

```powershell
.\.venv\Scripts\python.exe -m backend.inspect_dataset
.\.venv\Scripts\python.exe -m backend.train_model `
  --architecture EfficientNetV2S `
  --validation-fraction 0.1 `
  --test-fraction 0.1 `
  --seed 42
```

To measure performance on new camera or internet photos without training on
them, keep them separate under
`dataset\independent_test\<Component>\` and use the independent-evaluation
command below. Do not mix evaluation images into the raw training folders until
you have finished evaluating; otherwise they are no longer an independent test.

## Environment and model training

Use Python 3.12. TensorFlow and the other dependencies are listed in
`requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
$env:FLASK_SECRET_KEY = py -c "import secrets; print(secrets.token_hex(32))"
```

The current native-Windows TensorFlow environment exposes CPU only, not the
installed NVIDIA RTX 4050. Benchmark EfficientNetV2S before a long training run:

```powershell
py -m backend.train_model --benchmark --architecture EfficientNetV2S
```

The benchmark uses a few synthetic batches and estimates model-only epoch time; it
also reports model-only inference throughput. It does not measure image loading,
validation, or actual accuracy. It downloads ImageNet weights from the Keras
model-weight source if they are not cached. If the CPU benchmark is too slow, run
the same commands in a compatible WSL2/Linux CUDA environment.

Training uses only the raw folders; the supplied pre-augmented folder is excluded
to avoid leakage. Each class is split deterministically into 80% training, 10%
validation, and 10% held-out test data. Exact byte-for-byte duplicates stay in one
split, and duplicate images assigned conflicting labels stop training. Validation
data is used for checkpointing and selecting a rejection cutoff. The held-out
test data is evaluated only after selecting the validation
checkpoint and rejection cutoff; it is never used to tune or select them.

```powershell
.\.venv\Scripts\python.exe -m backend.train_model `
  --architecture EfficientNetV2S `
  --batch-size 4 `
  --early-stopping-patience 8 `
  --validation-fraction 0.1 `
  --test-fraction 0.1 `
  --seed 42
```

This trains the single supported EfficientNetV2S model with ImageNet weights and a
384 x 384 input. The supplied augmented directory is not used: random flips,
rotations, zoom, and contrast augmentation are applied online to raw training
images only. The model trains its classification head, fine-tunes the final
backbone layers at a lower learning rate, and uses validation macro-F1 for
checkpointing and early stopping. Early stopping waits for eight epochs without
meaningful macro-F1 improvement by default; change this with
`--early-stopping-patience`. This avoids ending a stage just because validation
loss briefly stalls.

The best checkpoint is copied to `backend/artifacts/best_ewaste_model.keras`.
Training writes `class_indices.json` with the exact output-index mapping used by
the app, plus `split_manifest.json` documenting the 80/10/10 assignment. Per-class
validation reports and confusion matrices are saved under `backend/artifacts/`.
The held-out test results are written to
`backend/artifacts/EfficientNetV2S_held_out_test_report.json` and its matching
confusion matrix files. A rejection cutoff is selected on validation data using both the best class's
softmax confidence and its score gap over the runner-up. It aims for 100%
accuracy among accepted validation predictions while retaining at least 50%
coverage, with no low cutoff that forces uncertain images to be labeled. The
reports show whether this target was achieved. This is only a validation target,
not a guarantee of perfect predictions. The app and independent evaluation
average predictions for each image and its horizontal mirror; uncertain results
are shown as unknown rather than being presented as reliable class labels.

Previously generated model artifacts are not accepted unless their model identity
is EfficientNetV2S and their class mapping/output matches the current 11 classes.
The compatible model artifacts included in this repository meet these
requirements. Retrain only when you want to update the model or its training data.

**No training command can guarantee 100% accuracy on future images.** New shapes,
camera angles, lighting, and unrepresented component types cannot be learned
without examples of them; the score-gap rejection can flag ambiguous results but
cannot recognize every unseen object. Check each class's held-out test
precision, recall, and confusion matrix; collect more correctly labeled,
representative examples for any confused classes, then retrain. Do not tune against
the held-out test set; doing so invalidates its evaluation. A reported 100% on a
finite test set would still not guarantee perfect real-world results.

### Teammate setup and training

Each teammate should use the same code revision and complete raw dataset, then
run these commands from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.inspect_dataset
.\.venv\Scripts\python.exe -m backend.train_model `
  --architecture EfficientNetV2S `
  --batch-size 4 `
  --head-epochs 10 `
  --fine-tune-epochs 12 `
  --early-stopping-patience 8 `
  --validation-fraction 0.1 `
  --test-fraction 0.1 `
  --seed 42
```

The inspection report must show all 11 expected classes and no corrupt raw
images. These settings are for CPU-only training; use `--batch-size 2` if memory
is tight. Training downloads ImageNet weights if they are not cached. Each teammate
trains locally and writes model artifacts under `backend/artifacts/`; use the
same machine/environment or distribute the resulting model and matching class
mapping/threshold artifacts together if teammates need identical predictions.

For a separate external evaluation set, keep it out of training and tuning. Place
it under `dataset/independent_test/<Component>/` and evaluate the finalized model
once:

```powershell
py -m backend.evaluate_independent
```

The independent evaluation refuses to run if the directory is absent, labels do
not map to model classes, images are invalid, or exact content overlaps any
training, validation, or held-out test image. Independent-test metrics remain
pending until this dataset has actually been added and evaluated.

## Run the application

On Windows, run the project with:

```powershell
.\run-project.ps1
```

Alternatively, run `.\run-project.bat`. The script creates the Python 3.12
environment if needed, installs missing dependencies, keeps a local Flask
secret, and starts the server.

Set `FLASK_SECRET_KEY` to a persistent random secret before running the server.
`FLASK_DEBUG=1` is available only for local development; debug is off by default.

```powershell
py -m backend.app
```

Open `http://localhost:5000`. The classify page accepts an uploaded or
camera-captured JPEG, PNG, or WebP up to 10 MB. The backend does not save
classification uploads. If the required model artifacts are missing or invalid,
`POST /api/classify` returns HTTP 503 rather than a placeholder prediction.

## Streamlit classifier

The standalone Streamlit interface reuses the saved classifier and supports both
image uploads and camera capture. Start it from the project root:

```powershell
python -m streamlit run backend\streamlit_app.py
```

The component recyclability and hazard lookup is defined in
`backend/component_info.py`. Unknown class names display `Unknown` for both
properties.

The classification endpoint is `POST /api/classify` with multipart field `image`
or a JSON `image` value containing a JPEG, PNG, or WebP base64 data URI.
## Account data notice

The tracked `users.json` contains account data and profile images; protect it as
private data. New registrations and password resets store PBKDF2 password hashes;
a successful login upgrades any legacy plaintext password in place. Configure
`FLASK_SECRET_KEY` outside the repository. Changing these files does not remove
any credentials already present in Git history.

## Email password recovery

The login page's **Forgot Password?** link opens the recovery dialog. The
backend emails a six-digit OTP that expires after 10 minutes and can be
re-requested after a 30-second cooldown. Five incorrect OTP attempts invalidate
the code. After verification, the new password must be at least eight characters
and is stored as the same PBKDF2 hash used for registration. The older email
reset-link endpoints remain available for compatibility.

No database migration is needed for this Flask project: user accounts are stored
in `users.json`; OTP digests and expiry timestamps are held in the backend
process, with only the random flow identifier in the signed browser session.

For Gmail, enable 2-Step Verification on the sending Google account and create an
App Password. Do not use the account's normal Google password. Copy the example
environment file and enter the App Password and sender address:

```powershell
Copy-Item .env.example backend\.env
notepad backend\.env
```

Set `SMTP_USERNAME` and `SMTP_FROM` to the Gmail sender address, `SMTP_PASSWORD`
to the 16-character Google App Password (spaces are optional), and
`SMTP_SERVER=smtp.gmail.com` with `SMTP_PORT=587`. Set `APP_BASE_URL` to the
public origin used to open the app (keep `http://localhost:5000` for local
development). Set `FLASK_SECRET_KEY` to a long, random secret and keep
`backend\.env` private; it is ignored by Git. SMTP settings are read from this
file directly when it exists, so they take precedence over inherited process
environment values. For example:

```powershell
py -c "import secrets; print(secrets.token_hex(32))"
```

Copy the printed value into `backend\.env` as `FLASK_SECRET_KEY`. Keep
`FLASK_COOKIE_SECURE=0` for local HTTP development; set it to `1` when serving the
site over HTTPS. The app loads `backend\.env` at startup. Install the added dependency
alongside the project requirements and start the backend:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run-project.ps1
```

Open `http://localhost:5000` and request an OTP using an address registered in
`users.json`. Enter the code delivered to that inbox to choose a new password.
Email delivery requires valid SMTP credentials and network access to Gmail.
Reset state is held in the running Flask process, so use one application
process for local development; a multi-worker deployment should use shared
server-side storage for reset state.

## Tests

Run the backend and dataset-pipeline tests with:

```powershell
py -m pytest
```
