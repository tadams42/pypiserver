"""The S3 backend, against a stubbed S3 client (no network)."""

import hashlib
import io

import pytest

pytest.importorskip("boto3")

from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from pypiserver.backend import PackageNotFound
from pypiserver.config import Config

CONTENT = b"wheel bytes" * 100
WHEEL = "foo_bar-1.0-py3-none-any.whl"


def make_backend(*settings: str):
    conf = Config.from_args(
        [
            "run",
            "--backend",
            "s3",
            "--backend-set",
            "bucket=b",
            "access_key=x",
            "secret_access_key=y",
            *settings,
        ]
    )
    return conf.backend.backend


@pytest.fixture
def backend():
    return make_backend("prefix=pkgs/", "region=eu-central-1")


@pytest.fixture
def stub(backend):
    with Stubber(backend.s3) as stubber:
        yield stubber
        stubber.assert_no_pending_responses()


def listing(*keys_etags):
    return {
        "Contents": [
            {"Key": key, "ETag": etag, "Size": 1} for key, etag in keys_etags
        ],
        "IsTruncated": False,
    }


def get_object_response(content=CONTENT):
    return {
        "Body": StreamingBody(io.BytesIO(content), len(content)),
        "ContentLength": len(content),
    }


def test_settings():
    backend = make_backend("region_name=us-west-2", "endpoint=http://s3:9000")
    assert backend.bucket == "b"
    assert backend.prefix == ""
    assert backend.s3.meta.region_name == "us-west-2"
    assert backend.s3.meta.endpoint_url == "http://s3:9000"


def test_bucket_is_required():
    with pytest.raises(ValueError, match="bucket"):
        Config.from_args(["run", "--backend", "s3"]).backend


def test_listing_strips_prefix_and_skips_non_packages(backend, stub):
    stub.add_response(
        "list_objects_v2",
        listing(
            (f"pkgs/{WHEEL}", '"e1"'),
            ("pkgs/README.txt", '"e2"'),
            ("pkgs/foo_bar-0.9.tar.gz", '"e3"'),
        ),
        {"Bucket": "b", "Prefix": "pkgs/"},
    )
    packages = {
        (p.pkgname, p.version, p.relfn, p.fn)
        for p in backend.get_all_packages()
    }
    assert packages == {
        ("foo_bar", "1.0", WHEEL, f"pkgs/{WHEEL}"),
        ("foo_bar", "0.9", "foo_bar-0.9.tar.gz", "pkgs/foo_bar-0.9.tar.gz"),
    }


def test_exists(backend, stub):
    stub.add_response(
        "head_object", {}, {"Bucket": "b", "Key": f"pkgs/{WHEEL}"}
    )
    stub.add_client_error("head_object", "404", http_status_code=404)
    assert backend.exists(WHEEL) is True
    assert backend.exists("nope-1.0.tar.gz") is False


def test_exists_raises_on_other_errors(backend, stub):
    stub.add_client_error("head_object", "403", http_status_code=403)
    with pytest.raises(Exception, match="403"):
        backend.exists(WHEEL)


def test_package_streams_with_length(backend, stub):
    stub.add_response(
        "get_object",
        get_object_response(),
        {"Bucket": "b", "Key": f"pkgs/{WHEEL}"},
    )
    with backend.package(WHEEL) as body:
        assert body.content_length == len(CONTENT)
        assert body.read() == CONTENT


def test_missing_package_is_package_not_found(backend, stub):
    stub.add_client_error("get_object", "NoSuchKey", http_status_code=404)
    with pytest.raises(PackageNotFound):
        with backend.package("nope-1.0.tar.gz"):
            pass


def test_digest_is_cached_per_etag(backend, stub):
    expected = "sha256=" + hashlib.sha256(CONTENT).hexdigest()
    key = f"pkgs/{WHEEL}"

    stub.add_response("list_objects_v2", listing((key, '"e1"')))
    (pkg,) = backend.get_all_packages()
    stub.add_response("get_object", get_object_response())
    assert backend.digest(pkg) == expected
    # Same ETag: no S3 call (the stubber would fail on an unexpected one).
    assert backend.digest(pkg) == expected

    # The object changed: a new ETag makes it read again.
    new_content = b"new bytes"
    stub.add_response("list_objects_v2", listing((key, '"e2"')))
    (pkg,) = backend.get_all_packages()
    stub.add_response("get_object", get_object_response(new_content))
    assert (
        backend.digest(pkg)
        == "sha256=" + hashlib.sha256(new_content).hexdigest()
    )


def test_digest_without_listing_asks_for_etag(backend, stub):
    from pypiserver.core import PkgFile

    pkg = PkgFile("foo_bar", "1.0", fn=f"pkgs/{WHEEL}", relfn=WHEEL)
    stub.add_response("head_object", {"ETag": '"e1"'})
    stub.add_response("get_object", get_object_response())
    assert (
        backend.digest(pkg) == "sha256=" + hashlib.sha256(CONTENT).hexdigest()
    )


def test_upload_and_remove_use_prefixed_keys(backend, stub):
    from pypiserver.core import PkgFile

    stub.add_response(
        "put_object",
        {},
        {
            "Bucket": "b",
            "Key": f"pkgs/{WHEEL}",
            "Body": ANY,
            "ChecksumAlgorithm": ANY,
        },
    )
    backend.add_package(WHEEL, io.BytesIO(CONTENT))
    stub.add_response(
        "delete_object", {}, {"Bucket": "b", "Key": f"pkgs/{WHEEL}"}
    )
    backend.remove_package(PkgFile("foo_bar", "1.0", relfn=WHEEL))
