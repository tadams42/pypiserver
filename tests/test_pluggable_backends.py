"""Pluggable storage backends: discovery, configuration and package serving."""

import gc
import io
import pathlib
import typing as t
from contextlib import contextmanager

import pytest
import webob
import webtest

from pypiserver import app as make_app
from pypiserver.backend import (
    Backend,
    BackendNotFound,
    BackendProxy,
    BackingFileNotFound,
    PkgFile,
    get_all_backends,
)
from pypiserver.config import Config, UpdateConfig

WHEEL = "foo_bar-1.0-py3-none-any.whl"
CONTENT = b"0123456789" * 1000


# --- discovery and configuration ---


def test_builtin_backends_are_entry_points():
    assert {"auto", "simple-dir", "cached-dir"} <= set(get_all_backends())


def test_unknown_backend_fails_at_config_time():
    with pytest.raises(BackendNotFound, match="available: .*simple-dir"):
        Config.from_args(["run", "--backend", "nope"])


def test_plugin_backend_is_loaded_by_name(monkeypatch):
    class FakeEntryPoint:
        name = "mem"

        def load(self):
            return MemoryBackend

    monkeypatch.setattr(
        "pypiserver.config.get_all_backends",
        lambda: {**get_all_backends(), "mem": FakeEntryPoint()},
    )
    conf = Config.from_args(["run", "--backend", "mem"])
    assert isinstance(conf.backend, BackendProxy)
    assert isinstance(conf.backend.backend, MemoryBackend)


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], {}),
        (["--backend-set", "bucket=b"], {"bucket": "b"}),
        (
            [
                "--backend-set",
                "bucket=b",
                "secret=a=b==",
                "--backend-set",
                "x=",
            ],
            {"bucket": "b", "secret": "a=b==", "x": ""},
        ),
    ],
)
def test_backend_set(args, expected):
    conf = Config.from_args(["run", *args])
    assert conf.backend_args == expected


@pytest.mark.parametrize("item", ["novalue", "=value"])
def test_backend_set_rejects_malformed_items(item):
    with pytest.raises(SystemExit):
        Config.from_args(["run", "--backend-set", item])


def test_update_config_has_empty_backend_args():
    conf = Config.from_args(["update"])
    assert isinstance(conf, UpdateConfig)
    assert conf.backend_args == {}


# --- serving packages from the default (file) backend ---


@pytest.fixture
def file_app(tmp_path: pathlib.Path):
    (tmp_path / WHEEL).write_bytes(CONTENT)
    return webtest.TestApp(
        make_app(
            roots=[tmp_path],
            authenticate=[],
            password_file=".",
            backend_arg="simple-dir",
        )
    )


def test_file_download_headers(file_app):
    resp = file_app.get(f"/packages/{WHEEL}")
    assert resp.body == CONTENT
    assert resp.content_type == "application/octet-stream"
    assert resp.headers["Content-Length"] == str(len(CONTENT))
    assert "Last-Modified" in resp.headers
    assert resp.headers["Accept-Ranges"] == "bytes"


def test_file_download_head(file_app):
    resp = file_app.head(f"/packages/{WHEEL}")
    assert resp.headers["Content-Length"] == str(len(CONTENT))
    assert resp.body == b""


def test_file_download_range(file_app):
    resp = file_app.get(f"/packages/{WHEEL}", headers={"Range": "bytes=0-9"})
    assert resp.status_int == 206
    assert resp.body == CONTENT[:10]


def test_file_download_missing(file_app):
    file_app.get("/packages/nope-1.0.tar.gz", status=404)


# --- serving packages from a non-file (stream) backend ---


class MemoryBackend(Backend):
    """A backend whose packages are not local files."""

    files: t.Dict[str, bytes] = {WHEEL: CONTENT, "foo_bar-1.0.tar.gz": CONTENT}

    def get_all_packages(self) -> t.Iterable[PkgFile]:
        for name in self.files:
            yield PkgFile("foo-bar", "1.0", relfn=name)

    def add_package(self, filename: str, stream: t.BinaryIO) -> None:
        self.files[filename] = stream.read()

    def remove_package(self, pkg: PkgFile) -> None:
        del self.files[pkg.relfn]

    def exists(self, filename: str) -> bool:
        return filename in self.files

    def digest(self, pkg: PkgFile) -> t.Optional[str]:
        return None

    open_streams = 0

    @contextmanager
    def package(self, filename: str) -> t.Generator[t.BinaryIO, t.Any, None]:
        if filename not in self.files:
            raise BackingFileNotFound(filename)
        stream = io.BytesIO(self.files[filename])
        MemoryBackend.open_streams += 1
        try:
            yield stream
        finally:
            stream.close()
            MemoryBackend.open_streams -= 1


@pytest.fixture
def stream_app(tmp_path: pathlib.Path):
    application = make_app(
        roots=[tmp_path],
        authenticate=[],
        password_file=".",
        backend_arg="simple-dir",
    )
    config = application._pypiserver_config
    config._backend = BackendProxy(MemoryBackend(config))
    return webtest.TestApp(application)


def test_stream_download_headers(stream_app):
    resp = stream_app.get(f"/packages/{WHEEL}")
    assert resp.body == CONTENT
    assert resp.content_type == "application/octet-stream"
    assert resp.headers["Content-Length"] == str(len(CONTENT))


def test_stream_download_guesses_type(stream_app):
    resp = stream_app.get("/packages/foo_bar-1.0.tar.gz")
    assert resp.content_type == "application/x-tar"


def test_stream_download_missing(stream_app):
    stream_app.get("/packages/nope-1.0.tar.gz", status=404)


def test_stream_stays_open_until_the_server_closes_the_body(stream_app):
    """WSGI servers (e.g. gunicorn) read the body after the app returns, and
    then close it; the backend's stream must stay open in between."""
    environ = webob.Request.blank(f"/packages/{WHEEL}").environ
    body = stream_app.app(environ, lambda status, headers: None)
    gc.collect()
    assert MemoryBackend.open_streams == 1
    assert b"".join(body) == CONTENT
    body.close()
    assert MemoryBackend.open_streams == 0
