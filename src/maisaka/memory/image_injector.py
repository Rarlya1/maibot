"""当前消息中图片的记忆召回与注入格式。

AstrBot 图片组件没有 binary_hash，按组件路径取已入库的资产哈希。入库仍在后台
进行时，直接读取原组件字节。检索范围由宿主记忆服务根据 chat_id 解析。
"""

from __future__ import annotations

from itertools import islice
from typing import Any, Awaitable, Callable, Dict, List, Sequence, Set, Tuple
import asyncio

from ....astrbot_compat.adapters.media import read_image_bytes
from ...A_memorix.core.image.component_paths import build_chat_external_ref, iter_message_image_components

IMAGE_MEMORY_REFERENCE_MARKER = "【图片记忆-内部参考】"


class ImageMemoryInjector:
    """对当前消息中的图片执行同图与相似图召回。"""

    async def build_injection_message(
        self,
        *,
        session_id: str,
        source_messages: Sequence[dict],
        search: Callable[..., Awaitable[Dict[str, Any]]],
    ) -> str:
        queries: List[Tuple[dict, str]] = []
        for message in reversed(source_messages):
            hashes = message.get("image_memory_hashes")
            for component_path, component in islice(iter_message_image_components(message["components"]), 3):
                external_ref = build_chat_external_ref(
                    chat_id=session_id,
                    message_id=message["message_id"],
                    component_path=component_path,
                )
                if hashes and component_path in hashes:
                    query = {"content_hash": hashes[component_path]}
                else:
                    query = {"image_bytes": await read_image_bytes(component)}
                queries.append((query, external_ref))
            if queries:
                break
        if not queries:
            return ""

        # 沿用记忆服务与模型请求的超时机制，避免把检索超时当作没有匹配。
        results = await asyncio.gather(*(
            search(
                action="search",
                **query,
                current_external_ref=external_ref,
                chat_id=session_id,
                session_id=session_id,
            )
            for query, external_ref in queries
        ))

        lines = [IMAGE_MEMORY_REFERENCE_MARKER, "以下内容来自当前图片的历史同图或相似图记录，仅作为回答依据。"]
        seen: Set[str] = set()
        for result in results:
            if result.get("success") is False:
                raise RuntimeError(str(result.get("error") or "图片记忆检索失败"))
            for hit in result.get("hits") or []:
                score = float(hit.get("similarity") or 0.0)
                match_kind = "同一图片" if hit.get("match_kind") == "exact_hash" else "相似图片"
                for observation in hit.get("observations") or []:
                    text = " ".join(str(observation.get("text") or "").split())
                    key = f"observation:{text}"
                    if text and key not in seen:
                        seen.add(key)
                        lines.append(f"- {match_kind} {score:.3f}：{text}")
                for memory in hit.get("related_memories") or []:
                    text = " ".join(str(memory.get("content") or "").split())
                    key = f"memory:{memory.get('target_type')}:{memory.get('target_id')}"
                    if text and key not in seen:
                        seen.add(key)
                        lines.append(f"- 关联记忆：{text}")
        return "\n".join(lines) if len(lines) > 2 else ""


image_memory_injector = ImageMemoryInjector()
