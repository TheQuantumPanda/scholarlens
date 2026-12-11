"""Application-owned, content-verified filesystem assets."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from scholarlens.core.evidence import AssetReference


class AssetIntegrityError(RuntimeError):
    """An asset is missing, unsafe, or does not match its stored digest."""


@dataclass(frozen=True)
class StagedAsset:
    namespace: str
    snapshot_id: str | None
    asset_id: str
    relative_path: str
    staging_path: str
    content_sha256: str
    media_type: str
    role: str

    @property
    def reference(self) -> AssetReference:
        return AssetReference(
            asset_id=self.asset_id,
            content_sha256=self.content_sha256,
            media_type=self.media_type,
        )


class AssetStore:
    """Store files beneath a caller-selected root using generated relative paths."""

    _ROLES = {"source_pdf", "visual_crop", "parser_artifact"}
    _EXTENSIONS = {"application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

    def __init__(self, root: str | Path) -> None:
        configured = Path(root).expanduser()
        configured.mkdir(parents=True, exist_ok=True)
        self.root = configured.resolve(strict=True)
        (self.root / "staging").mkdir(exist_ok=True)

    def resolve_relative(self, relative_path: str) -> Path:
        """Validate a portable relative path and reject resolved symlink escapes."""
        if not isinstance(relative_path, str) or not relative_path or "\\" in relative_path:
            raise AssetIntegrityError("asset path must be a nonempty portable relative path")
        posix = PurePosixPath(relative_path)
        windows = PureWindowsPath(relative_path)
        if posix.is_absolute() or windows.is_absolute() or windows.drive:
            raise AssetIntegrityError("absolute asset paths are not allowed")
        if any(part in ("", ".", "..") for part in relative_path.split("/")):
            raise AssetIntegrityError("unsafe asset path component")
        candidate = self.root.joinpath(*posix.parts)
        current = self.root
        for part in posix.parts:
            current = current / part
            if current.is_symlink():
                raise AssetIntegrityError("symlink components are not allowed beneath the storage root")
        return candidate

    def stage(
        self,
        content: bytes,
        *,
        namespace: str,
        snapshot_id: str | None = None,
        role: str,
        media_type: str,
        expected_sha256: str | None = None,
    ) -> StagedAsset:
        if not isinstance(content, bytes) or not content:
            raise ValueError("asset content must be nonempty bytes")
        if role not in self._ROLES:
            raise ValueError("unsupported application asset role")
        if not re.fullmatch(r"[0-9a-f]{32}", namespace):
            raise ValueError("asset namespace must be an application-generated workspace key")
        if role == "source_pdf" and snapshot_id is not None:
            raise ValueError("source PDFs cannot belong to extraction snapshots")
        if role != "source_pdf" and not (isinstance(snapshot_id, str) and re.fullmatch(r"snap_[0-9a-f]{32}", snapshot_id)):
            raise ValueError("extraction assets require a generated snapshot ID")
        if role == "visual_crop" and media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("visual crops require a supported image media type")
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("asset media type is required")
        digest = hashlib.sha256(content).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise AssetIntegrityError("asset content does not match the expected SHA-256")
        asset_id = "asset_" + uuid.uuid4().hex
        extension = self._EXTENSIONS.get(media_type, ".bin")
        relative_path = f"assets/{namespace}/{asset_id[:10]}/{asset_id}{extension}"
        staging_path = f"staging/{namespace}/{snapshot_id or 'source'}/{uuid.uuid4().hex}.stage"
        stage_file = self.resolve_relative(staging_path)
        stage_file.parent.mkdir(parents=True, exist_ok=True)
        stage_file = self.resolve_relative(staging_path)
        try:
            with stage_file.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            stage_file.unlink(missing_ok=True)
            raise
        return StagedAsset(namespace, snapshot_id, asset_id, relative_path, staging_path, digest, media_type, role)

    def place(self, staged: StagedAsset) -> str:
        """Verify and install a staged asset without replacing an existing file."""
        self._validate_staged(staged)
        source = self.resolve_relative(staged.staging_path)
        destination = self.resolve_relative(staged.relative_path)
        if not source.is_file():
            raise AssetIntegrityError("staged asset is missing")
        self._verify(source, staged.content_sha256)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination = self.resolve_relative(staged.relative_path)
        if destination.exists():
            self._verify(destination, staged.content_sha256)
            source.unlink()
            return staged.relative_path
        created = False
        try:
            with source.open("rb") as incoming, destination.open("xb") as outgoing:
                created = True
                shutil.copyfileobj(incoming, outgoing)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            self._verify(destination, staged.content_sha256)
        except FileExistsError as exc:
            if destination.is_file():
                self._verify(destination, staged.content_sha256)
            else:
                raise AssetIntegrityError("asset destination already exists") from exc
        except BaseException:
            if created:
                destination.unlink(missing_ok=True)
            raise
        source.unlink()
        return staged.relative_path

    def verify_staged(self, staged: StagedAsset, *, namespace: str, snapshot_id: str | None) -> None:
        self._validate_staged(staged)
        if staged.namespace != namespace or staged.snapshot_id != snapshot_id:
            raise AssetIntegrityError("staged asset ownership does not match the requested snapshot")
        source = self.resolve_relative(staged.staging_path)
        if not source.is_file():
            raise AssetIntegrityError("staged asset is missing")
        self._verify(source, staged.content_sha256)

    def discard_staged(self, staged: StagedAsset, *, namespace: str, snapshot_id: str | None) -> None:
        """Remove one caller-owned staging file, never a published asset."""
        self._validate_staged(staged)
        if staged.namespace != namespace or staged.snapshot_id != snapshot_id:
            raise AssetIntegrityError("staged asset ownership does not match the requested snapshot")
        self.resolve_relative(staged.staging_path).unlink(missing_ok=True)

    def _validate_staged(self, staged: StagedAsset) -> None:
        if not isinstance(staged, StagedAsset):
            raise AssetIntegrityError("invalid staged asset record")
        if not re.fullmatch(r"[0-9a-f]{32}", staged.namespace):
            raise AssetIntegrityError("invalid generated workspace namespace")
        if not re.fullmatch(r"asset_[0-9a-f]{32}", staged.asset_id):
            raise AssetIntegrityError("invalid generated asset identifier")
        if not re.fullmatch(r"[0-9a-f]{64}", staged.content_sha256):
            raise AssetIntegrityError("invalid staged asset digest")
        if staged.role not in self._ROLES or not staged.media_type:
            raise AssetIntegrityError("invalid staged asset metadata")
        if staged.role == "source_pdf" and staged.snapshot_id is not None:
            raise AssetIntegrityError("source asset has a snapshot identity")
        if staged.role != "source_pdf" and not (isinstance(staged.snapshot_id, str) and re.fullmatch(r"snap_[0-9a-f]{32}", staged.snapshot_id)):
            raise AssetIntegrityError("extraction asset has no valid snapshot identity")
        if staged.role == "visual_crop" and staged.media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise AssetIntegrityError("visual crop media type is unsupported")
        suffix = self._EXTENSIONS.get(staged.media_type, ".bin")
        expected_asset_path = f"assets/{staged.namespace}/{staged.asset_id[:10]}/{staged.asset_id}{suffix}"
        if staged.relative_path != expected_asset_path:
            raise AssetIntegrityError("staged destination is not application generated")
        if not re.fullmatch(rf"staging/{staged.namespace}/{staged.snapshot_id or 'source'}/[0-9a-f]{{32}}\.stage", staged.staging_path):
            raise AssetIntegrityError("staging path is not application generated")

    def read_verified(self, relative_path: str, expected_sha256: str) -> bytes:
        path = self.resolve_relative(relative_path)
        if not path.is_file():
            raise AssetIntegrityError("registered asset is missing")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise AssetIntegrityError("asset SHA-256 does not match persisted metadata")
        return content

    def validate_registered_path(self, relative_path: str, *, namespace: str, asset_id: str, media_type: str) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", namespace) or not re.fullmatch(r"asset_[0-9a-f]{32}", asset_id):
            raise AssetIntegrityError("registered asset identity is invalid")
        suffix = self._EXTENSIONS.get(media_type, ".bin")
        if relative_path != f"assets/{namespace}/{asset_id[:10]}/{asset_id}{suffix}":
            raise AssetIntegrityError("registered asset path crosses its workspace namespace or identity")
        self.resolve_relative(relative_path)

    def digest(self, relative_path: str) -> str:
        path = self.resolve_relative(relative_path)
        if not path.is_file():
            raise AssetIntegrityError("registered asset is missing")
        return self._hash_file(path)

    def _verify(self, path: Path, expected_sha256: str) -> None:
        actual = self._hash_file(path)
        if actual != expected_sha256:
            raise AssetIntegrityError("asset SHA-256 does not match persisted metadata")

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
