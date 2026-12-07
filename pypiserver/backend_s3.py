"""A storage backend that keeps packages in an S3 (or S3-compatible) bucket.

Install with the ``s3`` extra and select it with ``--backend s3``. Settings
are passed with ``--backend-set KEY=VALUE``:

- ``bucket`` (required): bucket name
- ``prefix``: key prefix, e.g. ``packages/`` (default: none)
- ``region``: bucket region; ``default_region`` and ``region_name`` are
  accepted as aliases
- ``endpoint``: endpoint URL, for S3-compatible services
- ``access_key``, ``secret_access_key``: credentials; when omitted, boto3's
  usual lookup applies (``AWS_ACCESS_KEY_ID`` etc., instance role, ...)

``bucket`` and ``prefix`` may also come from the ``PYPISERVER_BACKEND_S3_BUCKET``
and ``PYPISERVER_BACKEND_S3_PREFIX`` environment variables.

Each package file is one object, keyed ``<prefix><filename>``, so a bucket
can be filled or inspected with any S3 tool.
"""

import hashlib
import logging
import os
import typing as t
from contextlib import contextmanager

import boto3
from botocore.exceptions import ClientError

from .backend import Backend, BackingFileNotFound
from .core import PkgFile
from .pkg_helpers import guess_pkgname_and_version

if t.TYPE_CHECKING:
    from .config import _ConfigCommon as Configuration

log = logging.getLogger(__name__)

_REGION_KEYS = ("region", "default_region", "region_name")


class _Body:
    """A package's object body: a readable stream with a known length."""

    def __init__(self, body: t.Any, content_length: int):
        self._body = body
        self.content_length = content_length

    def read(self, size: int = -1) -> bytes:
        return self._body.read(None if size < 0 else size)

    def close(self) -> None:
        self._body.close()


def _is_not_found(exc: ClientError) -> bool:
    error = exc.response.get("Error", {})
    return error.get("Code") in ("404", "NoSuchKey", "NotFound")


class S3Backend(Backend):
    def __init__(self, config: "Configuration"):
        super().__init__(config)
        args = config.backend_args
        self.bucket = args.get(
            "bucket", os.environ.get("PYPISERVER_BACKEND_S3_BUCKET", "")
        )
        if not self.bucket:
            raise ValueError("The s3 backend needs --backend-set bucket=...")
        self.prefix = args.get(
            "prefix", os.environ.get("PYPISERVER_BACKEND_S3_PREFIX", "")
        )

        client_args: t.Dict[str, str] = {}
        if endpoint := args.get("endpoint"):
            client_args["endpoint_url"] = endpoint
        if access_key := args.get("access_key"):
            client_args["aws_access_key_id"] = access_key
        if secret_access_key := args.get("secret_access_key"):
            client_args["aws_secret_access_key"] = secret_access_key
        for key in _REGION_KEYS:
            if region := args.get(key):
                client_args["region_name"] = region
                break

        self.s3 = boto3.client("s3", **client_args)
        # Digests are costly (the whole object is read), so they are cached
        # by key and ETag: a changed object gets a new ETag.
        self._etags: t.Dict[str, str] = {}
        self._digests: t.Dict[t.Tuple[str, str], str] = {}

    def _key(self, filename: str) -> str:
        return f"{self.prefix}{filename}"

    def get_all_packages(self) -> t.Iterable[PkgFile]:
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                relfn = key[len(self.prefix) :]
                parsed = guess_pkgname_and_version(relfn)
                if not parsed:
                    continue
                self._etags[key] = obj["ETag"]
                name, version = parsed
                yield PkgFile(
                    pkgname=name, version=version, fn=key, relfn=relfn
                )

    def add_package(self, filename: str, stream: t.BinaryIO) -> None:
        self.s3.upload_fileobj(
            Fileobj=stream, Bucket=self.bucket, Key=self._key(filename)
        )

    def remove_package(self, pkg: PkgFile) -> None:
        key = self._key(pkg.relfn or "")
        self.s3.delete_object(Bucket=self.bucket, Key=key)
        self._etags.pop(key, None)

    def exists(self, filename: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(filename))
        except ClientError as exc:
            if _is_not_found(exc):
                return False
            raise
        return True

    def digest(self, pkg: PkgFile) -> t.Optional[str]:
        if self.hash_algo is None or pkg.relfn is None:
            return None
        key = self._key(pkg.relfn)
        etag = self._etags.get(key)
        if etag is None:
            etag = self.s3.head_object(Bucket=self.bucket, Key=key)["ETag"]
            self._etags[key] = etag
        cached = self._digests.get((key, etag))
        if cached is None:
            digester = hashlib.new(self.hash_algo)
            with self.package(pkg.relfn) as body:
                for block in iter(lambda: body.read(2**16), b""):
                    digester.update(block)
            cached = f"{self.hash_algo}={digester.hexdigest()}"
            self._digests[(key, etag)] = cached
        return cached

    @contextmanager
    def package(self, filename: str) -> t.Generator[t.BinaryIO, t.Any, None]:
        try:
            obj = self.s3.get_object(
                Bucket=self.bucket, Key=self._key(filename)
            )
        except ClientError as exc:
            if _is_not_found(exc):
                raise BackingFileNotFound(filename) from exc
            raise
        body = _Body(obj["Body"], obj["ContentLength"])
        try:
            yield t.cast(t.BinaryIO, body)
        finally:
            body.close()
