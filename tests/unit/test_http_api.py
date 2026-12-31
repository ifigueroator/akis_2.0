from fastapi.testclient import TestClient

from src.core.http_api import create_akis_http_app


def test_http_api_health_and_token_protection() -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    app = create_akis_http_app(health_eval_fn=fake_health, api_token="secret-123")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    assert client.get("/akis/status").status_code == 401
    r_ok = client.get("/akis/status", headers={"x-akis-token": "secret-123"})
    assert r_ok.status_code == 200
    assert r_ok.json()["version"] == "2.0.0"
    assert r_ok.json()["robotics_enabled"] is False


def test_kiosk_ui_action_and_photos(tmp_path) -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    actions_called = []

    async def fake_action(action: str, value) -> dict:
        actions_called.append((action, value))
        if action == "bad_action":
            raise ValueError("Acción desconocida")
        return {"ok": True, "action": action, "kiosk": {"proactive_enabled": bool(value)}}

    photo = tmp_path / "vision_20261226_010203.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xe0testjpeg")

    def fake_photo_path(name: str):
        if name != photo.name:
            return None
        return photo

    app = create_akis_http_app(
        health_eval_fn=fake_health,
        api_token="secret-123",
        kiosk_state_fn=lambda: {"mode": "EN ESPERA", "volume_percent": 60},
        kiosk_action_fn=fake_action,
        photos_list_fn=lambda: [photo.name],
        photo_path_fn=fake_photo_path,
    )
    client = TestClient(app)

    r_kiosk = client.get("/kiosk")
    assert r_kiosk.status_code == 200
    assert "AKIS 2.0" in r_kiosk.text
    assert "secret-123" not in r_kiosk.text

    r_status = client.get("/akis/status", headers={"x-akis-token": "secret-123"})
    assert r_status.status_code == 200
    assert r_status.json()["kiosk"]["volume_percent"] == 60

    assert client.post("/akis/action", json={"action": "set_proactive", "value": True}).status_code == 401
    r_act = client.post(
        "/akis/action",
        headers={"x-akis-token": "secret-123"},
        json={"action": "set_proactive", "value": True},
    )
    assert r_act.status_code == 200
    assert actions_called == [("set_proactive", True)]

    r_bad = client.post(
        "/akis/action",
        headers={"x-akis-token": "secret-123"},
        json={"action": "bad_action"},
    )
    assert r_bad.status_code == 400

    assert client.get("/akis/photos").status_code == 401
    r_photos = client.get("/akis/photos", headers={"x-akis-token": "secret-123"})
    assert r_photos.status_code == 200
    assert r_photos.json() == {"photos": [photo.name]}

    r_img = client.get(f"/akis/photos/{photo.name}?token=secret-123")
    assert r_img.status_code == 200
    assert r_img.content.startswith(b"\xff\xd8\xff")

    assert client.get("/akis/photos/..%2F..%2Fetc%2Fpasswd?token=secret-123").status_code == 404


def test_tft_renderer_with_wifi_bars() -> None:
    from src.display.renderer import AccessibleUIRenderer
    from src.interfaces.display import DisplayMode, DisplayState

    renderer = AccessibleUIRenderer()
    for sig, conn in ((100, True), (55, True), (15, True), (0, False)):
        buf = renderer.render_rgb888(
            DisplayState(
                mode=DisplayMode.IDLE,
                title="AKIS 2.0",
                wifi_connected=conn,
                wifi_ssid="WiFi_Mesh-585837" if conn else "",
                wifi_signal=sig,
                remote_in_use=not conn,
                user_label="Iván",
            )
        )
        assert len(buf) == 480 * 320 * 3


def test_tablet_vision_and_audio_endpoints() -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    async def fake_frame(jpeg_bytes: bytes) -> dict:
        return {"ok": True, "recognized": True, "user_label": "Hola, Iván", "bytes": len(jpeg_bytes)}

    async def fake_audio(pcm_bytes: bytes, sr: int, *, require_wake: bool = False) -> dict:
        return {
            "ok": True,
            "heard": "hola",
            "reply": "hola",
            "sample_rate": sr,
            "require_wake": require_wake,
            "bytes": len(pcm_bytes),
        }

    app = create_akis_http_app(
        health_eval_fn=fake_health,
        api_token="secret-123",
        kiosk_state_fn=lambda: {"mode": "EN ESPERA", "tablet_mode": False},
        tablet_frame_fn=fake_frame,
        tablet_audio_fn=fake_audio,
    )
    client = TestClient(app)

    assert client.post("/akis/vision/frame", content=b"123").status_code == 401
    assert client.post("/akis/vision/frame", headers={"x-akis-token": "secret-123"}, content=b"").status_code == 400
    r_f = client.post("/akis/vision/frame", headers={"x-akis-token": "secret-123"}, content=b"\xff\xd8\xfftest")
    assert r_f.status_code == 200
    assert r_f.json()["recognized"] is True

    assert client.post("/akis/audio", content=b"1234").status_code == 401
    assert client.post("/akis/audio", headers={"x-akis-token": "secret-123"}, content=b"").status_code == 400
    r_a = client.post(
        "/akis/audio?sample_rate=16000&require_wake=1",
        headers={"x-akis-token": "secret-123"},
        content=b"\x00\x01" * 100,
    )
    assert r_a.status_code == 200
    assert r_a.json()["sample_rate"] == 16000
    assert r_a.json()["require_wake"] is True

    assert client.get("/akis/events").status_code == 401


def test_enroll_endpoint_auth_and_validation() -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    async def fake_enroll(name: str, images: list[str]) -> dict:
        if name == "bad":
            raise ValueError("Sin rostro claro")
        return {"ok": True, "user_id": "local-123", "display_name": name, "samples_saved": len(images)}

    app = create_akis_http_app(
        health_eval_fn=fake_health,
        api_token="secret-123",
        enroll_fn=fake_enroll,
    )
    client = TestClient(app)

    assert client.post("/akis/enroll", json={"display_name": "Ana", "images_b64": ["abc"]}).status_code == 401
    r_bad = client.post(
        "/akis/enroll",
        headers={"x-akis-token": "secret-123"},
        json={"display_name": "bad", "images_b64": ["abc"]},
    )
    assert r_bad.status_code == 400

    r_ok = client.post(
        "/akis/enroll",
        headers={"x-akis-token": "secret-123"},
        json={"display_name": "Carolina", "images_b64": ["img1", "img2", "img3"]},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["samples_saved"] == 3


def test_tablet_audio_stream_and_rear_camera_skip() -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    seen_recognize = []

    async def fake_frame(jpeg_bytes: bytes, *, recognize: bool = True) -> dict:
        seen_recognize.append(recognize)
        return {"ok": True, "recognized": False, "cam_status": "rear" if not recognize else "no_face"}

    async def fake_stream(pcm_bytes: bytes, sr: int, *, require_wake: bool = False):
        yield {"type": "heard", "heard": "hola"}
        yield {"type": "sentence", "text": "Hola po.", "audio_wav_b64": "UklGRg==", "source": "odonato"}
        yield {"type": "done", "heard": "hola", "reply": "Hola po.", "source": "odonato"}

    app = create_akis_http_app(
        health_eval_fn=fake_health,
        api_token="secret-123",
        tablet_frame_fn=fake_frame,
        tablet_audio_stream_fn=fake_stream,
    )
    client = TestClient(app)

    r_rear = client.post(
        "/akis/vision/frame?recognize=0",
        headers={"x-akis-token": "secret-123"},
        content=b"\xff\xd8\xfftest",
    )
    assert r_rear.status_code == 200
    assert r_rear.json()["cam_status"] == "rear"
    assert seen_recognize == [False]

    assert client.post("/akis/audio_stream", content=b"1234").status_code == 401
    r_st = client.post(
        "/akis/audio_stream?sample_rate=16000",
        headers={"x-akis-token": "secret-123"},
        content=b"\x00\x01" * 100,
    )
    assert r_st.status_code == 200
    lines = [ln for ln in r_st.text.strip().splitlines() if ln]
    assert len(lines) == 3
    assert '"type": "sentence"' in lines[1]

