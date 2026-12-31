from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
import asyncio

from maibot.src.services.image_writeback_journal import ImageWritebackJournal
from maibot.src.services.memory_flow_service import ImageMemoryWritebackService


class ImageWritebackTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.plugin = SimpleNamespace(
            data_dir=root, image_memory_enabled=True, memory_scope=Mock(), image_manager=Mock(),
        )
        self.plugin.image_manager.get_cached_image_description.return_value = ""
        self.service = SimpleNamespace(
            plugin=self.plugin, image_memory=AsyncMock(), _config={"image_memory": {"job_max_retries": 5}},
        )
        self.journal = ImageWritebackJournal(root / "image_writeback.sqlite3")
        self.journal.enqueue("chat", "mid", "user", 1.0, "原话", {"0": b"one", "3.1": b"two"})

    async def test_restart_replays_failed_components_and_frees_bytes(self) -> None:
        self.journal.enqueue("chat", "mid", "user", 2.0, "重复", {"3": b"other"})
        worker = ImageMemoryWritebackService(self.service)
        success = {"success": True, "content_hash": "digest"}
        self.service.image_memory.side_effect = [success, {"success": False, "error": "离线"}, success, success]
        await worker.start()
        self.addAsyncCleanup(worker.shutdown)
        async with asyncio.timeout(5):
            while not worker.list_jobs()["items"][0]["attempts"]:
                await asyncio.sleep(0.01)
        await worker.shutdown()
        self.assertIsNone(self.journal.next_job())
        self.assertIn("离线", worker.list_jobs()["items"][0]["last_error"])
        self.assertNotIn("components", worker.list_jobs()["items"][0])
        restarted = ImageMemoryWritebackService(self.service)
        self.addAsyncCleanup(restarted.shutdown)
        with patch("maibot.src.services.image_writeback_journal.time.time", return_value=10**10):
            await restarted.start()
            async with asyncio.timeout(5):
                while not restarted.list_jobs("done")["total"]:
                    await asyncio.sleep(0.01)
        calls = [call.kwargs for call in self.service.image_memory.await_args_list]
        self.assertEqual(calls[:2], calls[2:])
        self.assertEqual(calls[1]["image_bytes"], b"two")
        self.assertEqual(calls[1]["user_statement"], "原话")
        self.assertEqual(calls[1]["external_ref"], "chat:chat:mid:3.1")
        with self.journal._connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM image_writeback_components").fetchone()[0], 0)

    async def test_filter_change_blocks_pending_write(self) -> None:
        self.plugin.memory_scope.allowed.return_value = False
        worker = ImageMemoryWritebackService(self.service)
        self.addAsyncCleanup(worker.shutdown)
        await worker.start()
        async with asyncio.timeout(5):
            while not worker.list_jobs("done")["total"]:
                await asyncio.sleep(0.01)
        self.plugin.memory_scope.allowed.assert_called_once_with("chat", "user")
        self.service.image_memory.assert_not_awaited()

    async def test_cancel_inflight_and_manage_exhausted_jobs(self) -> None:
        worker = ImageMemoryWritebackService(self.service)
        waiting = asyncio.Queue(maxsize=1)
        await waiting.put("blocked")
        with patch.object(worker, "_handle_message", side_effect=waiting.put) as handler:
            await worker.start()
            async with asyncio.timeout(5):
                while not handler.await_count:
                    await asyncio.sleep(0.01)
            await worker.shutdown()
        self.journal.fail(self.journal.next_job(), "错误", 1)
        self.assertEqual(worker.list_jobs("failed")["total"], 1)
        self.assertEqual(self.journal.retry_failed(), 1)
        job = self.journal.next_job()
        self.assertEqual(job["attempts"], 0)
        self.assertEqual(job["components"][0]["image_bytes"], b"one")
        self.journal.fail(job, "错误", 1)
        self.assertEqual(self.journal.discard_failed(), 1)
        with self.journal._connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM image_writeback_components").fetchone()[0], 0)
