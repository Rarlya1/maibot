"""图片资产启动恢复的状态迁移。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from maibot.src.A_memorix.core.image.asset_store import ImageAssetStore
from maibot.src.A_memorix.core.image.runtime import ImageMemoryRuntime
from maibot.src.A_memorix.core.storage.metadata_store import MetadataStore


class ImageAssetRecoveryTest(TestCase):
    def test_missing_referenced_file_is_marked_without_startup_error(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = MetadataStore(root / "metadata")
            metadata.connect()
            self.addCleanup(metadata.close)
            assets = ImageAssetStore(root / "assets", max_bytes=1024, max_pixels=1024)
            content_hash = "a" * 64
            storage_key = f"{content_hash}.jpg"
            metadata.upsert_image_asset(
                content_hash=content_hash,
                storage_key=storage_key,
                mime_type="image/jpeg",
                byte_size=2,
                width=1,
                height=1,
            )
            metadata.upsert_image_occurrence(
                asset_id=content_hash,
                external_ref="test:image:1",
                source_kind="user",
                scope_type="chat",
                chat_id="chat",
            )
            runtime = ImageMemoryRuntime(
                metadata_store=metadata,
                asset_store=assets,
                embedder=None,
                vector_root=root / "vectors",
                config={},
                persist_vector_store=lambda *_args: None,
            )

            result = runtime.reconcile_assets()

            self.assertEqual(result["issues"], [])
            self.assertEqual(result["missing_files"], [{"asset_id": content_hash, "storage_key": storage_key}])
            self.assertEqual(metadata.get_image_asset(content_hash)["status"], "missing")
