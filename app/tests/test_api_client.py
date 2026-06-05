from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from app.client.seethrough_client import SeeThroughApiError, SeeThroughClient, encode_multipart


class ApiClientTest(unittest.TestCase):
    def test_health_uses_base_url_and_auth_header(self) -> None:
        captured = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                return b'{"data":{"status":"ok"},"request_id":"req_test"}'

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["authorization"] = request.headers.get("Authorization")
            captured["timeout"] = timeout
            return Response()

        with patch("app.client.seethrough_client.urlopen", fake_urlopen):
            response = SeeThroughClient("http://example.test/api", api_key="secret", timeout=12).health()

        self.assertEqual(response["data"]["status"], "ok")
        self.assertEqual(captured["url"], "http://example.test/api/v1/health")
        self.assertEqual(captured["authorization"], "Bearer secret")
        self.assertEqual(captured["timeout"], 12)

    def test_list_masks_builds_query_string(self) -> None:
        captured = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                return b'{"data":{"items":[],"total":0}}'

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            return Response()

        with patch("app.client.seethrough_client.urlopen", fake_urlopen):
            response = SeeThroughClient("http://example.test").list_masks(q="hand", visible=False, has_depth=True)

        self.assertEqual(response["data"]["total"], 0)
        self.assertIn("/v1/masks?", captured["url"])
        self.assertIn("q=hand", captured["url"])
        self.assertIn("visible=false", captured["url"])
        self.assertIn("has_depth=true", captured["url"])

    def test_multipart_encodes_fields_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "input.png"
            image_path.write_bytes(b"fake-png")
            body, content_type = encode_multipart(
                {"profile": "balanced", "experimental_part_salvage": False},
                {"file": image_path},
            )

        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'name="profile"', body)
        self.assertIn(b"balanced", body)
        self.assertIn(b'name="experimental_part_salvage"', body)
        self.assertIn(b"false", body)
        self.assertIn(b'filename="input.png"', body)
        self.assertIn(b"fake-png", body)

    def test_error_envelope_is_preserved(self) -> None:
        payload = {"error": {"code": "bad", "message": "Broken request"}, "request_id": "req_bad"}

        def fake_urlopen(_request, timeout=None):
            raise HTTPError(
                url="http://example.test/v1/jobs",
                code=400,
                msg="Bad Request",
                hdrs=None,
                fp=io.BytesIO(json.dumps(payload).encode("utf-8")),
            )

        with patch("app.client.seethrough_client.urlopen", fake_urlopen):
            with self.assertRaises(SeeThroughApiError) as raised:
                SeeThroughClient("http://example.test").get("/v1/jobs")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.payload["error"]["code"], "bad")
        self.assertIn("Broken request", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
