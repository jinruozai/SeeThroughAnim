from __future__ import annotations

import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen


class SeeThroughApiError(RuntimeError):
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None, message: str | None = None) -> None:
        self.status_code = status_code
        self.payload = payload or {}
        error = self.payload.get("error") if isinstance(self.payload, dict) else None
        text = message or (error or {}).get("message") or f"HTTP {status_code}"
        super().__init__(str(text))


class SeeThroughClient:
    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.timeout = float(timeout)

    def health(self) -> dict[str, Any]:
        return self.get("/v1/health")

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.get(f"/v1/jobs/{job_id}")

    def list_parts(self, **params: Any) -> dict[str, Any]:
        return self.get("/v1/parts", params={key: value for key, value in params.items() if value is not None})

    def list_masks(self, **params: Any) -> dict[str, Any]:
        return self.get("/v1/masks", params={key: value for key, value in params.items() if value is not None})

    def quick_psd(self, image_path: str | Path, **fields: Any) -> dict[str, Any]:
        return self.post_multipart("/v1/quick/psd", fields=fields, files={"file": Path(image_path)})

    def quick_package(self, image_path: str | Path, **fields: Any) -> dict[str, Any]:
        return self.post_multipart("/v1/quick/package", fields=fields, files={"file": Path(image_path)})

    def wait_job(self, job_id: str, *, timeout_s: float = 900.0, interval_s: float = 2.0) -> dict[str, Any]:
        deadline = time.time() + float(timeout_s)
        while True:
            job = self.get_job(job_id)["data"]
            if job.get("status") in {"succeeded", "failed", "cancelled"}:
                return job
            if time.time() >= deadline:
                raise TimeoutError(f"Job did not finish before timeout: {job_id}")
            time.sleep(float(interval_s))

    def download(self, url_or_path: str, output_path: str | Path) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        request = Request(self._url(url_or_path), headers=self._headers())
        try:
            with urlopen(request, timeout=self.timeout) as response:
                output.write_bytes(response.read())
        except HTTPError as exc:
            raise self._error_from_http(exc) from exc
        return output

    def get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if params:
            query = urlencode({key: _field_value(value) for key, value in params.items() if value is not None})
            sep = "&" if "?" in path else "?"
            path = f"{path}{sep}{query}"
        return self.request("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        return self.request("POST", path, body=data, headers={"Content-Type": "application/json"})

    def post_multipart(
        self,
        path: str,
        *,
        fields: dict[str, Any] | None = None,
        files: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        body, content_type = encode_multipart(fields or {}, files or {})
        return self.request("POST", path, body=body, headers={"Content-Type": content_type})

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        merged_headers = self._headers()
        merged_headers.update(headers or {})
        request = Request(self._url(path), data=body, method=method, headers=merged_headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8")
        except HTTPError as exc:
            raise self._error_from_http(exc) from exc
        return json.loads(text) if text else {}

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "SeeThroughClient/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return urljoin(self.base_url, path.lstrip("/"))

    def _error_from_http(self, exc: HTTPError) -> SeeThroughApiError:
        payload: dict[str, Any] | None = None
        text = exc.read().decode("utf-8", errors="replace")
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                pass
        return SeeThroughApiError(exc.code, payload=payload, message=text or None)


def encode_multipart(fields: dict[str, Any], files: dict[str, Path]) -> tuple[bytes, str]:
    boundary = f"seethrough-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        if value is None:
            continue
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
                f"{_field_value(value)}\r\n".encode("utf-8"),
            ]
        )
    for name, path in files.items():
        file_path = Path(path)
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                (
                    f'Content-Disposition: form-data; name="{name}"; filename="{file_path.name}"\r\n'
                    f"Content-Type: {content_type}\r\n\r\n"
                ).encode("utf-8"),
                file_path.read_bytes(),
                b"\r\n",
            ]
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _field_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
