from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch

from maibot.astrbot_compat.adapters import memory
from maibot.src.A_memorix.core.embedding.api_adapter import EmbeddingAPIAdapter
from maibot.src.services.embedding_service import EmbeddingService


class EmbeddingCandidatesTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.primary, self.secondary = Mock(), Mock()
        for pid, provider in (("first", self.primary), ("second", self.secondary)):
            provider.provider_config = {"id": pid, "embedding_model": "example"}
            provider.get_dim.return_value = 2
            provider.get_embeddings = AsyncMock(return_value=[[1.0, 0.0]])
        self.context = Mock()
        self.context.get_all_embedding_providers.return_value = [self.secondary, self.primary]
        self.service = EmbeddingService(self.context, "first\nsecond")

    async def test_legacy_configuration_uses_only_first_host_provider(self) -> None:
        service = EmbeddingService(self.context, "")
        self.secondary.get_embeddings.side_effect = ValueError("离线")
        with self.assertRaisesRegex(ValueError, "离线"):
            await service.get_embeddings(["text"])
        self.primary.get_embeddings.assert_not_awaited()

    async def test_ordered_candidates_and_stable_index_identity(self) -> None:
        host = Mock(embedding_service=self.service)
        host._embedding_provider.return_value = self.primary
        host._embedding_model_name.return_value = "example"
        self.enterContext(patch.object(memory, "plugin", host))
        adapter = EmbeddingAPIAdapter(default_dimension=2)
        identity = adapter.get_embedding_configuration_key()
        self.secondary.provider_config["api_base"] = "https://backup.invalid/"
        self.primary.get_embeddings.side_effect = TimeoutError("offline")
        result = await adapter._get_embedding_direct("one", dimensions=2)
        self.assertEqual(result, [1.0, 0.0])
        self.primary.get_embeddings.assert_awaited_once_with(["one"])
        self.secondary.get_embeddings.assert_awaited_once_with(["one"])
        self.assertEqual(adapter.get_embedding_configuration_key(), identity)
        observed = adapter.get_embedding_fingerprint()
        self.assertEqual(observed["hash"], identity)
        self.assertNotEqual(observed["provider_hash"], identity)
        self.assertEqual(observed["provider"], "second")
        self.assertEqual(observed["base_url"], "https://backup.invalid")
        self.assertEqual(observed["source"], "observed")
        self.primary.get_embeddings.side_effect = None
        await adapter._get_embedding_direct("two", dimensions=2)
        self.assertEqual(self.secondary.get_embeddings.await_count, 1)

    async def test_transient_retries_back_off_and_failed_probe_is_not_cached(self) -> None:
        host = Mock(embedding_service=EmbeddingService(self.context, "first"))
        host._embedding_provider.return_value = self.primary
        host._embedding_model_name.return_value = "example"
        self.enterContext(patch.object(memory, "plugin", host))
        self.enterContext(patch.object(EmbeddingAPIAdapter, "_GLOBAL_DIMENSION_CACHE", {}))
        adapter = EmbeddingAPIAdapter(default_dimension=2, retry_config={
            "max_attempts": 3, "min_wait_seconds": 1, "max_wait_seconds": 2, "backoff_multiplier": 3,
        })
        self.primary.get_embeddings.side_effect = TimeoutError("offline")
        with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaises(TimeoutError):
                await adapter._detect_dimension()
            self.assertEqual(sleep.await_args_list, [call(1), call(2)])
        self.assertEqual(self.primary.get_embeddings.await_count, 3)
        self.assertFalse(adapter._dimension_detected)
        self.assertFalse(adapter._GLOBAL_DIMENSION_CACHE)
        self.primary.get_embeddings.side_effect = None
        self.assertEqual(await adapter._detect_dimension(), 2)
        self.assertEqual(self.primary.get_embeddings.await_count, 4)

    async def test_explicit_model_and_mixed_provider_failures_are_not_retried(self) -> None:
        host = Mock(embedding_service=self.service)
        host._embedding_provider.return_value = self.primary
        host._embedding_model_name.return_value = "example"
        self.enterContext(patch.object(memory, "plugin", host))
        with self.assertRaisesRegex(ValueError, "指定嵌入模型"):
            await EmbeddingAPIAdapter(model_name="other")._get_embedding_direct("text")
        self.primary.get_embeddings.side_effect = TimeoutError("offline")
        self.secondary.get_embeddings.side_effect = ValueError("bad request")
        with self.assertRaises(ExceptionGroup):
            await EmbeddingAPIAdapter(model_name="example")._get_embedding_direct("text")
        self.primary.get_embeddings.assert_awaited_once()
        self.secondary.get_embeddings.assert_awaited_once()

    async def test_backup_vector_never_enters_primary_cache(self) -> None:
        host = Mock(embedding_service=self.service)
        host._embedding_provider.return_value = self.primary
        host._embedding_model_name.return_value = "example"
        self.enterContext(patch.object(memory, "plugin", host))
        self.enterContext(patch.object(EmbeddingAPIAdapter, "_GLOBAL_TEXT_EMBEDDING_CACHE", {}))
        adapter = EmbeddingAPIAdapter(default_dimension=2, enable_cache=True)
        self.primary.get_embeddings.side_effect = [TimeoutError("offline"), [[0.0, 1.0]]]
        self.assertEqual(await adapter._get_embedding_direct("same", use_cache=True), [1.0, 0.0])
        self.assertEqual(await adapter._get_embedding_direct("same", use_cache=True), [0.0, 1.0])
        self.assertEqual(await adapter._get_embedding_direct("same", use_cache=True), [0.0, 1.0])
        self.assertEqual(self.primary.get_embeddings.await_count, 2)
        self.assertEqual(adapter.get_embedding_fingerprint()["provider"], "first")

    async def test_incompatible_spaces_and_dimensions_do_not_reach_model(self) -> None:
        self.secondary.provider_config["embedding_model"] = "other"
        with self.assertRaisesRegex(ValueError, "同一个模型"):
            await self.service.get_embeddings(["a"])
        self.secondary.provider_config["embedding_model"] = "example"
        self.secondary.get_dim.return_value = 3
        with self.assertRaisesRegex(ValueError, "维度"):
            self.service.candidates()
        self.secondary.get_dim.return_value = 2
        with self.assertRaisesRegex(ValueError, "维度"):
            await self.service.get_embeddings(["a"], dimensions=3)
        with self.assertRaisesRegex(ValueError, "未加载"):
            EmbeddingService(self.context, "missing").candidates()
        self.primary.get_embeddings.assert_not_awaited()
        self.secondary.get_embeddings.assert_not_awaited()

    async def test_exhaustion_preserves_both_errors(self) -> None:
        self.primary.get_embeddings.return_value = [[0.1]]
        self.secondary.get_embeddings.return_value = [[float("nan"), 0.1]]
        with self.assertRaises(ExceptionGroup) as errors:
            await self.service.get_embeddings(["a"])
        self.assertEqual(len(errors.exception.exceptions), 2)
        self.assertIn("维度", str(errors.exception.exceptions[0]))
        self.assertIn("非有限值", str(errors.exception.exceptions[1]))

    async def test_model_must_not_change_during_request(self) -> None:
        changed = EmbeddingService(self.context, "first")

        async def embed(texts):
            self.primary.provider_config["embedding_model"] = "other"
            return [[1.0, 0.0] for _ in texts]

        self.primary.get_embeddings.side_effect = embed
        with self.assertRaisesRegex(RuntimeError, "变更"):
            await changed.get_embeddings(["one"])
