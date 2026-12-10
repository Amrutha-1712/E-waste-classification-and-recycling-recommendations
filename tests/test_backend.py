from __future__ import annotations

import base64
from io import BytesIO
import json
import sys
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import backend.app as backend_app
import backend.model_service as model_service
from backend.evaluate_independent import evaluate
from backend.model_service import Classifier, ModelUnavailableError
from backend.dataset_tools import build_split_manifest, inspect_dataset
from PIL import Image


def _image_bytes(image_format: str = "JPEG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (32, 48), (35, 90, 145)).save(output, format=image_format)
    return output.getvalue()


def _client():
    backend_app.app.config.update(TESTING=True)
    return backend_app.app.test_client()


def _configure_smtp(monkeypatch):
    monkeypatch.setattr(
        backend_app,
        "BACKEND_ENV_FILE",
        backend_app.BACKEND_ENV_FILE.with_name("missing-test-smtp.env"),
    )
    monkeypatch.setenv("SMTP_SERVER", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "test-app-password")
    monkeypatch.setenv("SMTP_FROM", "sender@example.test")


def _run_background_threads_synchronously(monkeypatch):
    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(backend_app, "Thread", ImmediateThread)


def test_classification_requires_a_file():
    response = _client().post("/api/classify", data={})

    assert response.status_code == 400
    assert response.json["success"] is False


def test_feedback_endpoint_is_not_available():
    response = _client().post("/api/feedback", json={"overall_rating": 5})

    assert response.status_code == 404


def test_existing_pages_are_served_with_case_sensitive_template_names():
    client = _client()

    home = client.get("/")
    assert home.status_code == 200
    assert home.get_data(as_text=True).count('class="component-card"') == 11
    assert client.get("/register").status_code == 200
    assert client.get("/login").status_code == 200
    assert client.get("/classify").status_code == 200
    components = client.get("/components")
    assert components.status_code == 200
    assert components.get_data(as_text=True).count('class="component-card"') == 11


def test_auth_pages_only_offer_email_password_authentication():
    client = _client()
    login = client.get("/login").get_data(as_text=True)
    register = client.get("/register").get_data(as_text=True)
    recovery_path = client.get("/forgot-password").get_data(as_text=True)

    for page in (login, register, recovery_path):
        assert "Continue with Google" not in page

    assert 'id="loginForm"' in login
    assert 'id="forgotPasswordLink"' in login
    assert 'Forgot Password?' in login
    assert 'id="otpBoxes"' in login
    assert 'id="registerForm"' in register
    assert 'id="loginForm"' in recovery_path


def test_component_library_returns_the_eleven_supported_components():
    response = _client().get("/api/components")

    assert response.status_code == 200
    assert response.json["count"] == 11
    assert [item["dataset_name"] for item in response.json["components"]] == [
        "Battery",
        "Keyboard",
        "Motherboard",
        "RAM",
        "WifiCard",
        "Speaker",
        "HardDiskDrive",
        "LCDScreen",
        "SSD",
        "CPUFan",
        "Processor",
    ]


def test_training_rejects_removed_or_unexpected_classes():
    from backend.component_info import COMPONENT_INFO
    from backend.train_model import _validate_class_names

    _validate_class_names(list(COMPONENT_INFO))

    try:
        _validate_class_names([*COMPONENT_INFO, "TouchPad"])
    except RuntimeError as error:
        assert "11 supported components" in str(error)
    else:
        raise AssertionError("Training must reject a dataset with the removed class.")


def test_classifier_averages_views_and_accepts_valid_confidence_below_50_percent():
    class FakeModel:
        def predict(self, batch, verbose):
            assert batch.shape[0] == 2
            assert batch.shape[1:] == (384, 384, 3)
            return np.asarray([
                [0.32, 0.28, 0.40],
                [0.34, 0.26, 0.40],
            ])

    classifier = Classifier(
        FakeModel(),
        ["CPUFan", "SSD", "Keyboard"],
        rejection_threshold=0.20,
    )
    result = classifier.predict(Image.new("RGB", (32, 48), (100, 120, 140)))

    assert result["component"] == "Keyboard"
    assert result["classification_status"] == "classified"
    assert result["confidence"] == 0.40


def test_classifier_rejects_close_top_class_scores():
    class FakeModel:
        def predict(self, batch, verbose):
            return np.asarray(
                [
                    [0.48, 0.45, 0.04, 0.03],
                    [0.47, 0.46, 0.04, 0.03],
                ]
            )

    classifier = Classifier(
        FakeModel(),
        ["HardDiskDrive", "SSD", "Speaker", "Battery"],
        rejection_threshold=0.30,
    )
    result = classifier.predict(Image.new("RGB", (32, 48), (100, 120, 140)))

    assert result["confidence"] > classifier.rejection_threshold
    assert result["decision_score"] < classifier.rejection_threshold
    assert result["classification_status"] == "unknown"
    assert result["component"] == "Unknown or Unrecognized Component"


def test_classifier_rejects_scores_below_operational_cutoff():
    class FakeModel:
        def predict(self, batch, verbose):
            return np.asarray([
                [0.20, 0.20, 0.20, 0.20, 0.20],
                [0.20, 0.20, 0.20, 0.20, 0.20],
            ])

    classifier = Classifier(
        FakeModel(),
        ["CPUFan", "SSD", "Keyboard", "Battery", "RAM"],
        rejection_threshold=0.50,
    )
    result = classifier.predict(Image.new("RGB", (32, 48), (100, 120, 140)))

    assert result["component"] == "Unknown or Unrecognized Component"
    assert result["classification_status"] == "unknown"


def test_corrupt_image_is_rejected_before_model_loading(monkeypatch):
    def fail_if_called():
        raise AssertionError("The classifier should not load for corrupt input.")

    monkeypatch.setattr(backend_app, "get_classifier", fail_if_called)
    response = _client().post(
        "/api/classify",
        data={"image": (BytesIO(b"not an image"), "photo.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.json["message"] == "The image is invalid or corrupted."


def test_classifier_returns_component_result(monkeypatch):
    class FakeClassifier:
        def predict(self, image):
            assert image.mode == "RGB"
            return {
                "component": "Battery",
                "predicted_component": "Battery",
                "confidence": 0.985,
                "classification_status": "classified",
            }

    monkeypatch.setattr(backend_app, "get_classifier", FakeClassifier)
    response = _client().post(
        "/api/classify",
        data={"image": (BytesIO(_image_bytes()), "battery.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.json["component"] == "Battery"
    assert response.json["confidence"] == 98.5
    assert response.json["component_info"] == (
        "Component: Battery\nHazardous: Yes"
    )
    assert response.json["maps_url"] is None
    assert "recommendation" not in response.json


def test_classifier_returns_state_specific_google_maps_search_url(monkeypatch):
    class FakeClassifier:
        def predict(self, image):
            return {
                "component": "Battery",
                "predicted_component": "Battery",
                "confidence": 0.985,
                "classification_status": "classified",
            }

    monkeypatch.setattr(backend_app, "get_classifier", FakeClassifier)
    response = _client().post(
        "/api/classify",
        data={
            "image": (BytesIO(_image_bytes()), "battery.jpg"),
            "state": "Maharashtra",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.json["state"] == "Maharashtra"
    assert response.json["maps_url"] == (
        "https://www.google.com/maps/search/?api=1&query="
        "authorized+e-waste+recycling+centre+Maharashtra+India"
    )


def test_classifier_accepts_base64_data_uri(monkeypatch):
    class FakeClassifier:
        def predict(self, image):
            assert image.mode == "RGB"
            return {
                "component": "Battery",
                "predicted_component": "Battery",
                "confidence": 0.75,
                "classification_status": "classified",
            }

    monkeypatch.setattr(backend_app, "get_classifier", FakeClassifier)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(_image_bytes()).decode("ascii")
    response = _client().post("/api/classify", json={"image": data_uri})

    assert response.status_code == 200
    assert response.json["component"] == "Battery"


def test_missing_model_is_reported_as_unavailable(monkeypatch):
    def unavailable():
        raise ModelUnavailableError("No trained model is available.")

    monkeypatch.setattr(backend_app, "get_classifier", unavailable)
    response = _client().post(
        "/api/classify",
        data={"image": (BytesIO(_image_bytes()), "battery.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert "No trained model" in response.json["message"]


def test_old_class_mapping_requires_retraining(monkeypatch, tmp_path):
    model_path = tmp_path / "model.keras"
    class_indices_path = tmp_path / "class_indices.json"
    threshold_path = tmp_path / "rejection_threshold.json"
    model_path.touch()
    class_names = list(model_service.COMPONENT_INFO) + [
        f"RemovedComponent{index}" for index in range(14)
    ]
    class_indices_path.write_text(
        json.dumps({str(index): name for index, name in enumerate(class_names)}),
        encoding="utf-8",
    )
    threshold_path.write_text(json.dumps({"threshold": 0.25}), encoding="utf-8")

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(load_model=lambda *_args, **_kwargs: object())
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    monkeypatch.setattr(model_service, "_classifier", None)
    monkeypatch.setattr(model_service, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_service, "CLASS_INDICES_PATH", class_indices_path)
    monkeypatch.setattr(model_service, "THRESHOLD_PATH", threshold_path)

    try:
        model_service.get_classifier()
    except ModelUnavailableError as error:
        assert "Retrain the model" in str(error)
    else:
        raise AssertionError("A model with the removed class set must be rejected.")


def test_model_output_must_match_current_class_mapping(monkeypatch, tmp_path):
    model_path = tmp_path / "model.keras"
    class_indices_path = tmp_path / "class_indices.json"
    threshold_path = tmp_path / "rejection_threshold.json"
    model_path.touch()
    class_indices_path.write_text(
        json.dumps(
            {
                str(index): name
                for index, name in enumerate(model_service.COMPONENT_INFO)
            }
        ),
        encoding="utf-8",
    )
    threshold_path.write_text(json.dumps({"threshold": 0.25}), encoding="utf-8")

    class FakeModel:
        output_shape = (None, 26)

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(load_model=lambda *_args, **_kwargs: FakeModel())
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    monkeypatch.setattr(model_service, "_classifier", None)
    monkeypatch.setattr(model_service, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_service, "CLASS_INDICES_PATH", class_indices_path)
    monkeypatch.setattr(model_service, "THRESHOLD_PATH", threshold_path)

    try:
        model_service.get_classifier()
    except ModelUnavailableError as error:
        assert "does not match its class mapping" in str(error)
    else:
        raise AssertionError("A 26-output model must not load with an 11-class mapping.")


def test_non_efficientnet_artifact_requires_retraining(monkeypatch, tmp_path):
    model_path = tmp_path / "model.keras"
    class_indices_path = tmp_path / "class_indices.json"
    threshold_path = tmp_path / "rejection_threshold.json"
    model_path.touch()
    class_indices_path.write_text(
        json.dumps(
            {
                str(index): name
                for index, name in enumerate(model_service.COMPONENT_INFO)
            }
        ),
        encoding="utf-8",
    )
    threshold_path.write_text(json.dumps({"threshold": 0.25}), encoding="utf-8")

    class FakeModel:
        name = "MobileNetV2_ewaste"
        output_shape = (None, len(model_service.COMPONENT_INFO))

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(load_model=lambda *_args, **_kwargs: FakeModel())
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    monkeypatch.setattr(model_service, "_classifier", None)
    monkeypatch.setattr(model_service, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_service, "CLASS_INDICES_PATH", class_indices_path)
    monkeypatch.setattr(model_service, "THRESHOLD_PATH", threshold_path)

    try:
        model_service.get_classifier()
    except ModelUnavailableError as error:
        assert "not the required EfficientNetV2S classifier" in str(error)
    else:
        raise AssertionError("A non-EfficientNetV2S model must be rejected.")


def test_old_rejection_threshold_requires_retraining(monkeypatch, tmp_path):
    model_path = tmp_path / "model.keras"
    class_indices_path = tmp_path / "class_indices.json"
    threshold_path = tmp_path / "rejection_threshold.json"
    model_path.touch()
    class_indices_path.write_text(
        json.dumps(
            {
                str(index): name
                for index, name in enumerate(model_service.COMPONENT_INFO)
            }
        ),
        encoding="utf-8",
    )
    threshold_path.write_text(json.dumps({"threshold": 0.25}), encoding="utf-8")

    class FakeModel:
        name = "EfficientNetV2S_ewaste"
        output_shape = (None, len(model_service.COMPONENT_INFO))

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(load_model=lambda *_args, **_kwargs: FakeModel())
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    monkeypatch.setattr(model_service, "_classifier", None)
    monkeypatch.setattr(model_service, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_service, "CLASS_INDICES_PATH", class_indices_path)
    monkeypatch.setattr(model_service, "THRESHOLD_PATH", threshold_path)

    try:
        model_service.get_classifier()
    except ModelUnavailableError as error:
        assert "outdated scoring method" in str(error)
    else:
        raise AssertionError("A threshold with legacy scoring must require retraining.")


def test_legacy_password_is_upgraded_after_successful_login(monkeypatch):
    users = {
        "legacy@example.test": {
            "username": "legacy-user",
            "email": "legacy@example.test",
            "password": "old-password",
            "items_recycled": 0,
            "points": 0,
        }
    }
    monkeypatch.setattr(backend_app, "load_users", lambda: users)
    monkeypatch.setattr(backend_app, "save_users", lambda changed: users.update(changed))

    response = _client().post(
        "/api/login",
        json={"username": "legacy-user", "password": "old-password"},
    )

    assert response.status_code == 200
    assert "password" not in users["legacy@example.test"]
    assert backend_app.verify_password(
        users["legacy@example.test"], "old-password"
    ) == (True, False)


def test_new_registrations_hash_password(monkeypatch):
    users = {}
    monkeypatch.setattr(backend_app, "load_users", lambda: users)
    monkeypatch.setattr(backend_app, "save_users", lambda changed: users.update(changed))

    response = _client().post(
        "/api/register",
        json={
            "username": "new-user",
            "email": "new@example.test",
            "password": "a-strong-password",
        },
    )

    assert response.status_code == 200
    user = users["new@example.test"]
    assert "password" not in user
    assert user["password_hash"].startswith("pbkdf2_sha256$")
    assert backend_app.verify_password(user, "a-strong-password") == (True, False)


def test_email_password_reset_link_is_single_use_and_updates_password(monkeypatch):
    _configure_smtp(monkeypatch)
    _run_background_threads_synchronously(monkeypatch)
    email = "reset@example.test"
    users = {
        email: {
            "username": "reset-user",
            "email": email,
            "password_hash": backend_app.hash_password("old-password"),
            "items_recycled": 0,
            "points": 0,
        }
    }
    delivered = []
    monkeypatch.setattr(backend_app, "load_users", lambda: users)
    monkeypatch.setattr(backend_app, "save_users", lambda changed: users.update(changed))
    monkeypatch.setattr(
        backend_app, "send_password_reset_email",
        lambda recipient, reset_url: delivered.append((recipient, reset_url)),
    )
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    client = _client()
    assert client.get("/forgot-password").status_code == 200
    response = client.post(
        "/api/password-reset/request-link",
        json={"email": email},
    )
    assert response.status_code == 200
    assert response.json["success"] is True
    assert email not in response.get_data(as_text=True)
    assert len(delivered) == 1
    recipient, reset_url = delivered[0]
    assert recipient == email
    token = parse_qs(urlsplit(reset_url).query)["token"][0]
    assert token not in response.get_data(as_text=True)
    digest = backend_app.password_reset_token_digest(token)
    assert 0 < backend_app.password_reset_tokens[digest]["expires_at"] - backend_app.time.time() <= 900

    reset_page = client.get(urlsplit(reset_url).path + "?" + urlsplit(reset_url).query)
    assert reset_page.status_code == 200
    assert reset_page.headers["Cache-Control"] == "no-store"
    assert reset_page.headers["Referrer-Policy"] == "no-referrer"
    assert client.get("/reset-password?token=invalid").status_code == 302
    assert client.post(
        "/api/password-reset/complete",
        json={"token": "invalid", "password": "new-password"},
    ).status_code == 400
    response = client.post(
        "/api/password-reset/complete",
        json={"token": token, "password": "new-password"},
    )
    assert response.status_code == 200
    assert backend_app.verify_password(users[email], "new-password") == (True, False)
    assert "password" not in users[email]
    assert client.post(
        "/api/password-reset/complete",
        json={"token": token, "password": "another-password"},
    ).status_code == 400


def test_email_password_reset_otp_verification_and_password_update(monkeypatch):
    _configure_smtp(monkeypatch)
    email = "otp-reset@example.test"
    users = {
        email: {
            "username": "otp-reset-user",
            "email": email,
            "password_hash": backend_app.hash_password("old-password"),
        }
    }
    delivered = []
    monkeypatch.setattr(backend_app, "load_users", lambda: users)
    monkeypatch.setattr(backend_app, "save_users", lambda changed: users.update(changed))
    monkeypatch.setattr(
        backend_app, "send_password_reset_otp",
        lambda recipient, otp: delivered.append((recipient, otp)),
    )
    monkeypatch.setattr(backend_app, "password_reset_otps", {})
    monkeypatch.setattr(backend_app, "password_reset_otp_requests", {})

    client = _client()
    response = client.post(
        "/api/password-reset/request-otp", json={"email": "missing@example.test"}
    )
    assert response.status_code == 404
    assert response.json["message"] == "Email not registered"

    response = client.post(
        "/api/password-reset/request-otp", json={"email": email}
    )
    assert response.status_code == 200
    assert response.json["message"] == "OTP sent to your email"
    assert email not in response.get_data(as_text=True)
    assert len(delivered) == 1
    recipient, otp = delivered[0]
    assert recipient == email
    assert len(otp) == 6 and otp.isdigit()

    with client.session_transaction() as browser_session:
        flow_id = browser_session["password_reset_flow_id"]
    stored_reset = backend_app.password_reset_otps[flow_id]
    assert stored_reset["otp_digest"] != otp
    assert 0 < stored_reset["expires_at"] - backend_app.time.time() <= 600

    wrong_otp = ("1" if otp[0] != "1" else "2") + otp[1:]
    response = client.post(
        "/api/password-reset/verify-otp", json={"otp": wrong_otp}
    )
    assert response.status_code == 400
    assert "incorrect" in response.json["message"].lower()
    response = client.post("/api/password-reset/verify-otp", json={"otp": otp})
    assert response.status_code == 200
    reset_page = client.get("/reset-password")
    assert reset_page.status_code == 200
    assert 'const resetMode = "otp"' in reset_page.get_data(as_text=True)

    response = client.post(
        "/api/password-reset/complete-otp", json={"password": "short"}
    )
    assert response.status_code == 400
    response = client.post(
        "/api/password-reset/complete-otp", json={"password": "new-password"}
    )
    assert response.status_code == 200
    assert response.json["message"] == "Password updated successfully"
    assert backend_app.verify_password(users[email], "new-password") == (True, False)
    assert flow_id not in backend_app.password_reset_otps


def test_password_reset_otp_resend_cooldown_and_expiry(monkeypatch):
    _configure_smtp(monkeypatch)
    email = "otp-expiry@example.test"
    sent = []
    monkeypatch.setattr(backend_app, "load_users", lambda: {email: {"email": email}})
    monkeypatch.setattr(
        backend_app, "send_password_reset_otp",
        lambda recipient, otp: sent.append((recipient, otp)),
    )
    monkeypatch.setattr(backend_app, "password_reset_otps", {})
    monkeypatch.setattr(backend_app, "password_reset_otp_requests", {})

    client = _client()
    assert client.post(
        "/api/password-reset/request-otp", json={"email": email}
    ).status_code == 200
    response = client.post(
        "/api/password-reset/request-otp", json={"email": email}
    )
    assert response.status_code == 429
    assert 0 < response.json["retry_after"] <= 30
    assert response.json["otp_active"] is True

    with client.session_transaction() as browser_session:
        flow_id = browser_session["password_reset_flow_id"]
    backend_app.password_reset_otps[flow_id]["expires_at"] = 0
    response = client.post(
        "/api/password-reset/verify-otp", json={"otp": sent[0][1]}
    )
    assert response.status_code == 400
    assert "expired" in response.json["message"].lower()

    backend_app.password_reset_otp_requests[email] -= 31
    response = client.post(
        "/api/password-reset/request-otp", json={"email": email}
    )
    assert response.status_code == 200
    assert len(sent) == 2


def test_password_reset_token_expires_and_resend_is_throttled(monkeypatch):
    _configure_smtp(monkeypatch)
    _run_background_threads_synchronously(monkeypatch)
    email = "expiry@example.test"
    users = {email: {"email": email}}
    sent = []
    monkeypatch.setattr(backend_app, "load_users", lambda: users)
    monkeypatch.setattr(
        backend_app, "send_password_reset_email",
        lambda recipient, link: sent.append((recipient, link)),
    )
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    client = _client()
    assert client.post(
        "/api/password-reset/request-link", json={"email": email}
    ).status_code == 200
    response = client.post(
        "/api/password-reset/request-link", json={"email": email}
    )
    assert response.status_code == 429
    assert response.json["retry_after"] > 0

    token = parse_qs(urlsplit(sent[0][1]).query)["token"][0]
    digest = backend_app.password_reset_token_digest(token)
    backend_app.password_reset_tokens[digest]["expires_at"] = 0
    response = client.get(f"/reset-password?token={token}")
    assert response.status_code == 302
    response = client.post("/api/password-reset/complete", json={
        "token": token, "password": "new-password"
    })
    assert response.status_code == 400
    assert "expired" in response.json["message"].lower()


def test_password_reset_email_configuration_failure_is_reported(monkeypatch):
    email = "smtp-error@example.test"
    monkeypatch.setattr(backend_app, "load_users", lambda: {email: {"email": email}})

    def fail_configuration():
        raise backend_app.SMTPConfigurationError("SMTP settings are missing")

    monkeypatch.setattr(backend_app, "get_smtp_settings", fail_configuration)
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    response = _client().post(
        "/api/password-reset/request-link",
        json={"email": email},
    )
    assert response.status_code == 503
    assert "not configured" in response.json["message"].lower()
    assert email not in backend_app.password_reset_tokens


def test_smtp_settings_prefer_backend_env_file_over_process_environment(
    tmp_path, monkeypatch
):
    smtp_env_file = tmp_path / ".env"
    smtp_env_file.write_text(
        "SMTP_SERVER=smtp.gmail.com\n"
        "SMTP_PORT=587\n"
        "SMTP_USERNAME=ewasteclassification023@gmail.com\n"
        "SMTP_PASSWORD=file-app-password\n"
        "SMTP_FROM=ewasteclassification023@gmail.com\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(backend_app, "BACKEND_ENV_FILE", smtp_env_file)
    monkeypatch.setenv("SMTP_USERNAME", "old-sender@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "old-app-password")
    monkeypatch.setenv("SMTP_FROM", "old-sender@example.test")

    assert backend_app.get_smtp_settings() == (
        "smtp.gmail.com",
        587,
        "ewasteclassification023@gmail.com",
        "file-app-password",
        "ewasteclassification023@gmail.com",
    )


def test_password_reset_email_uses_configured_starttls_smtp(monkeypatch):
    sent = {"messages": []}

    class FakeSMTP:
        def __init__(self, server, port, timeout):
            sent["connection"] = (server, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def ehlo(self):
            sent["ehlo"] = True

        def starttls(self, context):
            sent["starttls"] = context is not None

        def login(self, username, password):
            sent["credentials"] = (username, password)

        def send_message(self, message):
            sent["messages"].append(message)

    monkeypatch.setattr(
        backend_app,
        "BACKEND_ENV_FILE",
        backend_app.BACKEND_ENV_FILE.with_name("missing-test-smtp.env"),
    )
    monkeypatch.setenv("SMTP_SERVER", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "test-app-password")
    monkeypatch.setenv("SMTP_FROM", "sender@example.test")
    monkeypatch.setattr(backend_app.smtplib, "SMTP", FakeSMTP)

    backend_app.send_password_reset_email(
        "recipient@example.test",
        "http://localhost:5000/reset-password?token=test-token",
    )
    backend_app.send_password_reset_otp("recipient@example.test", "123456")

    assert sent["connection"] == ("smtp.gmail.com", 587, 15)
    assert sent["starttls"] is True
    assert sent["credentials"] == ("sender@example.test", "test-app-password")
    link_message, otp_message = sent["messages"]
    assert link_message["To"] == "recipient@example.test"
    assert link_message["From"] == "sender@example.test"
    assert "test-token" in link_message.get_body(preferencelist=("plain",)).get_content()
    assert otp_message["To"] == "recipient@example.test"
    assert otp_message["From"] == "sender@example.test"
    assert "123456" in otp_message.get_body(preferencelist=("plain",)).get_content()


def test_password_reset_request_returns_before_email_finishes(monkeypatch):
    email = "background@example.test"
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    monkeypatch.setattr(backend_app, "load_users", lambda: {email: {"email": email}})
    monkeypatch.setattr(
        backend_app, "get_smtp_settings",
        lambda: ("smtp.gmail.com", 587, "sender@example.test", "secret", "sender@example.test"),
    )

    def delayed_send(_recipient, _reset_url):
        started.set()
        release.wait(5)
        finished.set()

    monkeypatch.setattr(backend_app, "send_password_reset_email", delayed_send)
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    try:
        response = _client().post(
            "/api/password-reset/request-link",
            json={"email": email},
        )
        assert response.status_code == 200
        assert started.wait(1)
        assert not finished.is_set()
    finally:
        release.set()
    assert finished.wait(2)


def test_smtp_authentication_failure_is_logged_and_reset_can_be_retried(monkeypatch, caplog):
    _configure_smtp(monkeypatch)
    _run_background_threads_synchronously(monkeypatch)
    email = "smtp-auth@example.test"
    monkeypatch.setattr(backend_app, "load_users", lambda: {email: {"email": email}})

    def fail_auth(*_args):
        raise backend_app.smtplib.SMTPAuthenticationError(535, b"Authentication failed")

    monkeypatch.setattr(backend_app, "send_password_reset_email", fail_auth)
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    response = _client().post(
        "/api/password-reset/request-link",
        json={"email": email},
    )
    assert response.status_code == 200
    assert "SMTP authentication failed" in caplog.text
    assert not backend_app.password_reset_tokens
    assert not backend_app.password_reset_requests


def test_smtp_connection_failure_is_logged_and_reset_can_be_retried(monkeypatch, caplog):
    _configure_smtp(monkeypatch)
    _run_background_threads_synchronously(monkeypatch)
    email = "smtp-connect@example.test"
    monkeypatch.setattr(backend_app, "load_users", lambda: {email: {"email": email}})

    def fail_connection(*_args):
        raise backend_app.smtplib.SMTPServerDisconnected("connection lost")

    monkeypatch.setattr(backend_app, "send_password_reset_email", fail_connection)
    monkeypatch.setattr(backend_app, "password_reset_tokens", {})
    monkeypatch.setattr(backend_app, "password_reset_requests", {})

    response = _client().post(
        "/api/password-reset/request-link",
        json={"email": email},
    )
    assert response.status_code == 200
    assert "Could not connect to the SMTP server" in caplog.text
    assert not backend_app.password_reset_tokens
    assert not backend_app.password_reset_requests


def test_split_is_deterministic_and_stratified(tmp_path):
    raw_root = tmp_path / "Raw Data"
    for folder in ("1. Battery", "2. RAM"):
        class_dir = raw_root / folder
        class_dir.mkdir(parents=True)
        class_offset = 0 if folder == "1. Battery" else 120
        for index in range(10):
            image = Image.new("RGB", (30, 40), (index * 10 + class_offset, 30, 90))
            image.save(class_dir / f"image-{index}.jpg", format="JPEG")

    first = build_split_manifest(tmp_path, seed=7)
    second = build_split_manifest(tmp_path, seed=7)
    assert first["train"] == second["train"]
    assert first["validation"] == second["validation"]
    assert first["test"] == second["test"]
    assert first["counts"]["train"] == {"Battery": 8, "RAM": 8}
    assert first["counts"]["validation"] == {"Battery": 1, "RAM": 1}
    assert first["counts"]["test"] == {"Battery": 1, "RAM": 1}


def test_exact_duplicate_images_stay_in_one_split(tmp_path):
    raw_root = tmp_path / "Raw Data"
    class_dir = raw_root / "1. Battery"
    class_dir.mkdir(parents=True)
    shared = _image_bytes()
    (class_dir / "copy-a.jpg").write_bytes(shared)
    (class_dir / "copy-b.jpg").write_bytes(shared)
    Image.new("RGB", (30, 40), (220, 20, 50)).save(class_dir / "other.jpg")
    Image.new("RGB", (30, 40), (15, 220, 50)).save(class_dir / "last.jpg")

    manifest = build_split_manifest(tmp_path, seed=3)
    split_by_path = {
        item["path"]: split
        for split in ("train", "validation", "test")
        for item in manifest[split]
    }

    assert split_by_path[str(class_dir / "copy-a.jpg")] == split_by_path[
        str(class_dir / "copy-b.jpg")
    ]


def test_rejection_threshold_targets_validation_accuracy_without_test_data():
    from backend.train_model import _select_rejection_threshold

    scores = np.asarray([
        [0.90, 0.10],
        [0.80, 0.20],
        [0.60, 0.40],
        [0.55, 0.45],
    ])
    threshold, accepted_accuracy, accepted_count, target_met = (
        _select_rejection_threshold(
            scores,
            [0, 0, 1, 0],
            target_accuracy=1.0,
            minimum_coverage=0.5,
        )
    )

    assert np.isclose(threshold, 0.7)
    assert accepted_accuracy == 1.0
    assert accepted_count == 2
    assert target_met is True


def test_rejection_threshold_reports_when_validation_cannot_reach_target():
    from backend.train_model import _select_rejection_threshold

    scores = np.asarray([
        [0.90, 0.10],
        [0.80, 0.20],
        [0.70, 0.30],
        [0.60, 0.40],
    ])
    _threshold, accepted_accuracy, accepted_count, target_met = (
        _select_rejection_threshold(
            scores,
            [1, 0, 1, 1],
            target_accuracy=1.0,
            minimum_coverage=0.5,
        )
    )

    assert accepted_accuracy < 1.0
    assert accepted_count >= 2
    assert target_met is False


def test_rejection_threshold_can_exceed_old_false_acceptance_cap():
    from backend.train_model import _select_rejection_threshold

    scores = np.asarray([
        [0.90, 0.10],
        [0.80, 0.20],
        [0.60, 0.40],
        [0.55, 0.45],
    ])
    threshold, accepted_accuracy, accepted_count, target_met = (
        _select_rejection_threshold(
            scores,
            [0, 0, 1, 0],
            target_accuracy=1.0,
            minimum_coverage=0.5,
        )
    )

    assert np.isclose(threshold, 0.7)
    assert accepted_accuracy == 1.0
    assert accepted_count == 2
    assert target_met is True


def test_training_evaluation_averages_original_and_flipped_views():
    from backend.train_model import _predict_mirrored_average

    class FakeModel:
        def predict(self, batch, verbose):
            assert tuple(batch.shape) == (4, 384, 384, 3)
            first_pixel = np.asarray(batch[:, 0, 0, 0])
            return np.stack((first_pixel, 1.0 - first_pixel), axis=1)

    images = np.zeros((2, 384, 384, 3), dtype=np.float32)
    images[0, :, 0, 0] = 1.0
    result = _predict_mirrored_average(FakeModel(), images)

    np.testing.assert_allclose(result[0], [0.5, 0.5])
    np.testing.assert_allclose(result[1], [0.0, 1.0])


def test_training_dataset_applies_exif_orientation(tmp_path):
    from backend.train_model import _dataset_from_records

    image_path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20), (255, 0, 0)).save(
        image_path, format="JPEG", exif=exif
    )
    dataset = _dataset_from_records(
        [{"path": str(image_path), "label": 0}], batch_size=1, training=False
    )
    images, _ = next(iter(dataset))
    red_pixels = np.asarray(images[0])[:, :, 0] > 200
    rows, columns = np.where(red_pixels)

    assert rows.max() - rows.min() > columns.max() - columns.min()


def test_dataset_audit_reports_cross_split_exact_duplicates(tmp_path):
    raw_root = tmp_path / "Raw Data" / "Raw Data" / "1. Battery"
    augmented_root = tmp_path / "Augmented Data" / "Augmented Data" / "1. Battery"
    raw_root.mkdir(parents=True)
    augmented_root.mkdir(parents=True)
    image = _image_bytes()
    (raw_root / "raw.jpg").write_bytes(image)
    (augmented_root / "copy.jpg").write_bytes(image)

    report = inspect_dataset(tmp_path)

    assert report["class_count"] == 1
    assert report["split_totals"] == {"raw": 1, "augmented": 1}
    assert len(report["exact_duplicates"]) == 1
    assert report["corrupt_images"] == []


def test_dataset_audit_accepts_missing_augmented_split(tmp_path):
    raw_class = tmp_path / "Raw Data" / "Raw Data" / "1. Battery"
    raw_class.mkdir(parents=True)
    (raw_class / "battery.jpg").write_bytes(_image_bytes())

    report = inspect_dataset(tmp_path)

    assert report["augmented_data_present"] is False
    assert report["class_count"] == 1
    assert report["split_totals"] == {"raw": 1, "augmented": 0}
    assert report["classes"][0]["augmented"] == 0


def test_independent_evaluation_stays_pending_when_dataset_is_missing(tmp_path):
    missing_test_root = tmp_path / "independent_test"

    try:
        evaluate(missing_test_root)
    except FileNotFoundError as error:
        assert "evaluation remains pending" in str(error)
    else:
        raise AssertionError("Independent evaluation should not proceed without test data.")
