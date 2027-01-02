"""插件可视化视图的后端 API。

路由统一以插件名为前缀注册；视图端通过 bridge 以相对路径调用，无需拼前缀。

五组能力：

- `settings*`  配置读写与运行时摘要；
- `emoji*`     表情包浏览、注册/取消注册、改标签、删图；
- `learning*`  表达方式与黑话的浏览、审核、删除；
- `memory*`    记忆检索、图谱、时间线、情节、来源与人物画像；
- `planner-traces*`  Planner 记录与工具调用详情。

表情包与学习内容的管理动作直接落到 `features.db`，与运行期读写共用
同一把库锁，因此不需要额外的一致性处理。
"""

from astrbot.api import logger
from astrbot.api.star import StarTools
from astrbot.api.web import error_response, json_response, request
from astrbot.core.umo_alias import build_umo_alias_map, parse_umo, serialize_umo_alias
from typing import Any, Dict, Iterable, Optional
import asyncio
import base64
import io

from ...src.A_memorix.core.storage.metadata_store import PARAGRAPH_SCOPE_CTE
from ...src.common.async_work import run_sync_work
from ...src.config.config import global_config
from ...src.emoji_system import run_emoji_cache_cleanup
from ...src.emoji_system.semantic_match import schedule_emoji_index
from ...src.person_info.person_info import get_person_id
from ...src.services import sharing_group_service
from ...src.services.embedding_service import EmbeddingService
from ...src.services.image_writeback_journal import ImageWritebackJournal
from ..utils import PlannerTraceStore
from .settings import PluginSettings

PLUGIN_NAME = "maibot"

# 表情文件的 MIME 映射，用于把原图编码成 data URL 传给视图
_IMAGE_MIME = {
    ".avif": "image/avif",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

# 列表缩略图边长（像素）。表情网格每格约 130px，320 足够覆盖 2x 屏
_THUMB_SIZE = 320


def _thumbnail(data: bytes, size: int) -> str | None:
    """把图片缩成正方形缩略图，返回 base64（JPEG）。

    动图取首帧。纯色/线条类的 PNG 转 JPEG 可能反而变大，因此只在结果
    确实更小时采用；缩放失败返回 `None`，由调用方决定退回原图。
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            frame = img.convert("RGBA")
            frame.thumbnail((size, size))
            # JPEG 不支持透明通道，铺白底避免透明区域变黑
            canvas = Image.new("RGB", frame.size, (255, 255, 255))
            canvas.paste(frame, mask=frame.split()[3])
            buffer = io.BytesIO()
            canvas.save(buffer, format="JPEG", quality=82, optimize=True)
    except Exception as e:
        logger.debug(f"[MaiBot] 生成表情缩略图失败: {e}")
        return None
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    # 压缩后反而更大时说明原图很小，交给调用方回退
    if len(encoded) >= len(base64.b64encode(data)):
        return None
    return encoded

# (路径后缀, 处理方法名, HTTP 方法, 描述)
_ROUTES = (
    ("settings", "get_settings", ["GET"], "MaiBot view settings"),
    ("settings/save", "save_settings", ["POST"], "MaiBot view save settings"),
    ("status", "get_status", ["GET"], "MaiBot runtime status"),
    ("emoji/list", "list_emojis", ["GET"], "MaiBot emoji list"),
    ("emoji/stats", "emoji_stats", ["GET"], "MaiBot emoji stats"),
    ("emoji/file/<file_hash>", "emoji_file", ["GET"], "MaiBot emoji image"),
    ("emoji/ban", "ban_emoji", ["POST"], "MaiBot emoji ban"),
    ("emoji/register", "register_emoji", ["POST"], "MaiBot emoji register"),
    ("emoji/tags", "update_emoji_tags", ["POST"], "MaiBot emoji tags"),
    ("emoji/delete", "delete_emoji", ["POST"], "MaiBot emoji delete"),
    ("emoji/cleanup", "run_emoji_cleanup", ["POST"], "MaiBot emoji cleanup"),
    ("learning/expressions/reviews", "expression_reviews", ["GET"], "MaiBot expression reviews"),
    ("learning/expressions/vector-spaces", "expression_vector_spaces", ["GET"], "MaiBot expression vector spaces"),
    ("learning/expressions/vector-spaces/delete", "delete_expression_vector_space", ["POST"], "MaiBot delete expression space"),
    ("learning/expressions/reviews/<review_log_id>/approve", "approve_expression_review_log", ["POST"], "MaiBot restore expression"),
    ("learning/expressions/review/stats", "review_stats", ["GET"], "MaiBot review stats"),
    ("learning/expressions/review/list", "review_list", ["GET"], "MaiBot review list"),
    ("learning/expressions/review/batch", "batch_review_expressions", ["POST"], "MaiBot batch review"),
    ("learning/expressions", "list_expressions", ["GET"], "MaiBot expressions"),
    ("learning/expressions/check", "check_expressions", ["POST"], "MaiBot expression review"),
    ("learning/expressions/delete", "delete_expressions", ["POST"], "MaiBot expression delete"),
    ("learning/jargons", "list_jargons", ["GET"], "MaiBot jargons"),
    ("learning/jargons/update", "update_jargon", ["POST"], "MaiBot jargon update"),
    ("learning/jargons/status", "set_jargon_status", ["POST"], "MaiBot jargon status"),
    ("learning/jargons/delete", "delete_jargons", ["POST"], "MaiBot jargon delete"),
    ("memory/admin", "memory_admin", ["POST"], "MaiBot memory management"),
    ("memory/paragraphs", "list_paragraphs", ["GET"], "MaiBot memory paragraphs"),
    ("memory/records/search", "search_memory_records", ["GET"], "MaiBot memory search"),
    ("memory/graph", "get_memory_graph", ["GET"], "MaiBot memory graph"),
    ("memory/timeline", "get_memory_timeline", ["GET"], "MaiBot memory timeline"),
    ("memory/episodes", "list_memory_episodes", ["GET"], "MaiBot memory episodes"),
    ("memory/sources", "list_memory_sources", ["GET"], "MaiBot memory sources"),
    ("memory/profiles", "list_profiles", ["GET"], "MaiBot memory profiles"),
    ("memory/profiles/override", "set_profile_override", ["POST"], "MaiBot profile override"),
    ("memory/profiles/<person_id>/evidence", "profile_evidence", ["GET"], "MaiBot profile evidence"),
    ("memory/profiles/<person_id>/evidence/correct", "correct_profile_evidence", ["POST"], "MaiBot profile evidence correction"),
    ("memory/profiles/<person_id>/aliases", "profile_aliases", ["GET"], "MaiBot profile aliases"),
    ("memory/profiles/<person_id>/aliases", "set_profile_aliases", ["POST", "PUT"], "MaiBot profile aliases update"),
    ("memory/profiles/<person_id>/aliases", "delete_profile_aliases", ["DELETE"], "MaiBot profile aliases reset"),
    ("memory/profiles/<person_id>/aliases/delete", "delete_profile_aliases", ["POST", "DELETE"], "MaiBot profile aliases reset"),
    ("sharing-groups", "list_groups", ["GET"], "MaiBot memory sharing groups"),
    ("sharing-groups", "save_group", ["POST"], "MaiBot create sharing group"),
    ("sharing-groups/<group_id>", "save_group", ["PUT"], "MaiBot update sharing group"),
    ("sharing-groups/<group_id>", "delete_group", ["DELETE"], "MaiBot delete sharing group"),
    ("memory/stats", "memory_stats", ["GET"], "MaiBot memory stats"),
    ("memory/delete", "delete_memory", ["POST"], "MaiBot memory delete"),
    ("planner-traces", "list_planner_traces", ["GET"], "MaiBot planner trace list"),
    ("planner-traces/<trace_id>", "get_planner_trace", ["GET"], "MaiBot planner trace detail"),
)

# 管理页一次最多返回的条目数，避免把整库塞进一次响应
_MAX_LIMIT = 500


def _limit(default: int = 100) -> int:
    value = request.query.get("limit", default, type=int)
    return max(1, min(value, _MAX_LIMIT))


class PageApi:
    """视图 API 入口，持有插件实例以读取运行时状态。"""

    def __init__(self, plugin) -> None:
        self.plugin = plugin
        self.settings = PluginSettings(plugin.config)

    def register_routes(self) -> None:
        for suffix, handler, methods, description in _ROUTES:
            self.plugin.context.register_web_api(
                f"/{PLUGIN_NAME}/{suffix}",
                getattr(self, handler),
                methods,
                description,
            )

    # ========== 配置 ==========

    async def get_settings(self):
        return json_response(
            {
                "fields": self.settings.snapshot(),
                "providers": self._provider_options(),
                "personas": await self._persona_options(),
            }
        )

    async def save_settings(self):
        payload = await request.json(default={})
        values = payload.get("values")
        if not isinstance(values, dict) or not values:
            return error_response("没有需要保存的配置项")
        try:
            if "memory_embedding_provider_ids" in values:
                EmbeddingService(self.plugin.context, values["memory_embedding_provider_ids"]).candidates()
            saved = self.settings.apply(values)
        except Exception as e:
            logger.warning(f"[MaiBot] 保存插件配置失败: {e}")
            return error_response(f"保存失败: {e}")
        # 重建前先让旧的图片管理器收尾：它持有描述构建的后台任务与派生的记忆
        # 同步，直接替换会把在途任务丢给无人回收的旧实例。
        await self.plugin.image_manager.shutdown()
        self.plugin.reload_settings()
        await self.plugin.memory_flow.start()
        await self.plugin.image_writeback.start()
        return json_response({"message": "saved", "values": saved})

    async def get_status(self):
        """运行时状态，用于设置页顶部摘要。"""
        runtimes = list(self.plugin.runtimes.values())
        missing = 0
        if global_config.a_memorix.plugin.enabled:
            async with self.plugin.memory_service.use_kernel() as kernel:
                counts = await run_sync_work(kernel.metadata_store.get_paragraph_vector_backfill_status_counts)
            missing = counts["pending"] + counts["running"] + counts["failed"]
        return json_response(
            {
                "locked_sessions": sum(runtime.is_locked() for runtime in runtimes),
                "pending_sessions": sum(bool(runtime.pending) for runtime in runtimes),
                "batch_sessions": sum(runtime.batch is not None for runtime in runtimes),
                "backoff_sessions": sum(
                    runtime._message_turn_scheduler._idle_backoff.get_delay_seconds(0) > 0
                    for runtime in runtimes if runtime.scene.is_group
                ),
                # 档位按会话取值，摘要里取群聊的那一档作为代表。
                "debounce_mode": global_config.chat.reply_timing.message_debounce_mode,
                # 缺失向量的段落数：写入时嵌入不可用会留下这类段落，由后台回填补齐
                "memory_missing_vector": missing,
            }
        )

    def _provider_options(self) -> list[dict]:
        """可选模型列表，供人格与模型下拉使用。"""
        try:
            providers = self.plugin.context.get_all_providers()
        except Exception:
            return []
        return [
            {"id": p.meta().id, "label": f"{p.meta().id} ({p.meta().model})"}
            for p in providers
        ]

    async def _persona_options(self) -> list[dict]:
        """可选人格列表。`Persona` 没有单独的显示名字段，标识即 `persona_id`。"""
        try:
            personas = await self.plugin.context.persona_manager.get_all_personas()
        except Exception as e:
            logger.warning(f"[MaiBot] 读取人格列表失败: {e}")
            return []
        return [{"id": p.persona_id, "label": p.persona_id} for p in personas]

    async def _session_names(self, session_ids: Iterable[str]) -> Dict[str, str]:
        """按宿主的会话别名和平台名称标注学习记录、记忆与 Planner 记录。"""
        ids = list(dict.fromkeys(session_ids))
        aliases = build_umo_alias_map(await self.plugin.context.get_db().get_umo_aliases(ids))
        names = {}
        for umo in ids:
            alias = serialize_umo_alias(aliases.get(umo), umo)
            parts = parse_umo(umo)
            name = alias["display_name"]
            if not alias["user_alias"]:
                if not alias["auto_name"] and (registered := self.plugin.chat_manager.get_session_name(umo)):
                    names[umo] = registered
                    continue
                name = alias["auto_name"] or parts["session_id"]
                if parts["message_type"] == "FriendMessage":
                    name = f"{name}的私聊"
            names[umo] = name
        return names

    # ========== Planner 记录 ==========

    async def list_planner_traces(self):
        session_id = request.query.get("session_id", "")
        store = PlannerTraceStore(StarTools.get_data_dir("maibot"))
        if request.query.get("view") == "sessions":
            items = await asyncio.to_thread(store.list_traces, session_id, _limit(), sessions_only=True)
        else:
            items = await asyncio.to_thread(store.list_traces, session_id, _limit())
        names = await self._session_names(item["session_id"] for item in items)
        return json_response({"items": items, "session_names": names})

    async def get_planner_trace(self, trace_id: str):
        store = PlannerTraceStore(StarTools.get_data_dir("maibot"))
        record = await asyncio.to_thread(store.read_trace, trace_id)
        if record is None:
            return error_response("Planner 记录不存在", status_code=404)
        return json_response(record)

    # ========== 表情包 ==========

    async def list_emojis(self):
        store = self.plugin.feature_store
        rows = store.list_emojis()
        items = []
        for row in rows:
            path = self.plugin.emoji_manager.path_of(row["path"])
            items.append(
                {
                    "file_hash": row["file_hash"],
                    "registered": bool(row["registered"]),
                    "is_banned": bool(row["is_banned"]),
                    "vlm_processed": bool(row["vlm_processed"]),
                    "emotion_tags": row["emotion_tags"],
                    "content_tags": row["content_tags"],
                    "use_count": row["use_count"],
                    "created_at": row["created_at"],
                    "last_use_at": row["last_use_at"],
                    "no_file": bool(row.get("no_file_flag")),
                    "file_exists": path.is_file(),
                    "filename": path.name,
                }
            )
        return json_response(
            {
                "items": items,
                "max_registered": global_config.emoji.max_reg_num,
                "registered_count": sum(1 for i in items if i["registered"]),
            }
        )

    async def emoji_stats(self):
        """表情包概览，供页面顶部摘要与清理面板展示。"""
        store = self.plugin.feature_store
        items = store.list_emojis()
        registered = [i for i in items if i["registered"]]
        emoji_cleanup = global_config.emoji.cache_cleanup
        return json_response(
            {
                "total": len(items),
                "registered": len(registered),
                "unregistered": len(items) - len(registered),
                "no_file": sum(1 for i in items if i.get("no_file_flag")),
                "max_registered": global_config.emoji.max_reg_num,
                "cleanup_enabled": global_config.emoji.cache_cleanup.enabled,
                "file_retention_days": emoji_cleanup.emoji_file_retention_days,
                "record_retention_days": emoji_cleanup.no_file_record_retention_days,
            }
        )

    async def emoji_file(self, file_hash: str):
        """按哈希返回表情图片，以 data URL 形式内联给视图。

        bridge 的 `apiGet` 只走 JSON，没有暴露可鉴权的静态 URL，因此二进制
        只能编码成 data URL 传回。表情里存在 2 MB 级的 GIF，原样内联会让
        列表明显卡顿，所以默认返回缩放到 320px 的静态缩略图；查看大图时
        带 `?full=1` 取原图。
        """
        row = self.plugin.feature_store.get_emoji(file_hash)
        if not row:
            return error_response("表情不存在", status_code=404)
        path = self.plugin.emoji_manager.path_of(row["path"])
        if not path.is_file():
            return error_response("表情文件已不存在", status_code=404)

        full = request.query.get("full") == "1"
        try:
            data = path.read_bytes()
        except OSError as e:
            return error_response(f"读取表情失败: {e}", status_code=500)

        mime = _IMAGE_MIME.get(path.suffix.lower(), "image/png")
        if full:
            encoded = base64.b64encode(data).decode("ascii")
            return json_response({"data_url": f"data:{mime};base64,{encoded}"})

        thumb = _thumbnail(data, _THUMB_SIZE)
        if thumb is None:
            # 缩放失败（格式不认识等）时退回原图，宁可慢也不留空白
            encoded = base64.b64encode(data).decode("ascii")
            return json_response({"data_url": f"data:{mime};base64,{encoded}"})
        return json_response({"data_url": f"data:image/png;base64,{thumb}"})

    async def ban_emoji(self):
        payload = await request.json(default={})
        file_hash = payload.get("file_hash")
        banned = payload.get("is_banned")
        if not file_hash or not isinstance(banned, bool):
            return error_response("请指定表情及禁用状态")
        if not self.plugin.feature_store.set_emoji_maintenance(file_hash, banned=banned):
            return error_response("表情不存在", status_code=404)
        return json_response({"file_hash": file_hash, "is_banned": banned})

    async def register_emoji(self):
        payload = await request.json(default={})
        file_hash = str(payload.get("file_hash") or "")
        registered = bool(payload.get("registered"))
        if not file_hash:
            return error_response("缺少 file_hash")
        store = self.plugin.feature_store
        if registered:
            record = store.get_emoji(file_hash)
            if record and record["is_banned"]:
                return error_response("请先解除表情禁用")
            # 手动注册只做上限校验，不套用自动收集那套「顶掉一张」的替换流程：
            # 替换要花一次模型调用、且对用户明确点名的这张表情没有意义。
            # 上限口径与上游一致：`do_replace=False` 时上游照常注册（允许超限），
            # 因此只有开启替换时才拦。
            if global_config.emoji.do_replace:
                manager = self.plugin.emoji_manager
                manager.max_reg = max(1, global_config.emoji.max_reg_num)
                current = len(store.list_emojis(registered_only=True))
                if current >= manager.max_reg:
                    return error_response("已达注册上限，请先在列表里取消注册一张")
        if not store.set_emoji_registered(file_hash, registered):
            return error_response("表情不存在", status_code=404)
        if registered:
            schedule_emoji_index(self.plugin.emoji_manager, file_hash)
        return json_response({"file_hash": file_hash, "registered": registered})

    async def update_emoji_tags(self):
        payload = await request.json(default={})
        file_hash = str(payload.get("file_hash") or "")
        if not file_hash:
            return error_response("缺少 file_hash")
        emotion = payload.get("emotion_tags")
        content = payload.get("content_tags")
        if emotion is not None and not isinstance(emotion, list):
            return error_response("emotion_tags 必须是数组")
        if content is not None and not isinstance(content, list):
            return error_response("content_tags 必须是数组")
        ok = self.plugin.feature_store.update_emoji_tags(
            file_hash, emotion_tags=emotion, content_tags=content
        )
        if not ok:
            return error_response("没有需要更新的字段或表情不存在")
        # 标签变了，旧向量描述的是旧标签，继续留着会让语义匹配按过期语义挑图。
        # 先清掉再重算，算不出来时该表情只是暂时不参与语义匹配。
        schedule_emoji_index(self.plugin.emoji_manager, file_hash)
        return json_response({"file_hash": file_hash, "emotion_tags": emotion, "content_tags": content})

    async def delete_emoji(self):
        payload = await request.json(default={})
        hashes = payload.get("file_hashes")
        if not isinstance(hashes, list) or not hashes:
            return error_response("缺少 file_hashes")
        store = self.plugin.feature_store
        removed = 0
        for file_hash in hashes:
            record = store.get_emoji(str(file_hash))
            if record and self.plugin.emoji_manager.delete_emoji(record, keep_desc=False):
                removed += 1
        return json_response({"removed": removed})

    async def run_emoji_cleanup(self):
        """手动触发一次清理，参数取当前配置。"""
        result = await run_sync_work(run_emoji_cache_cleanup, self.plugin.emoji_manager, global_config.emoji.cache_cleanup)
        return json_response({"result": {
            "files": result.removed_files,
            "bytes": result.removed_bytes,
            "marked_no_file": result.marked_no_file_records,
            "orphan_files": result.removed_orphan_files,
            "orphan_bytes": result.removed_orphan_bytes,
            "records": result.removed_records,
            "restored_flags": result.restored_file_flags,
            "skipped_registered": result.skipped_registered_files,
        }})

    # ========== 学习内容 ==========

    async def expression_reviews(self):
        session_id = request.query.get("session_id", "")
        passed = {"true": True, "false": False}.get(request.query.get("passed"))
        rows = await run_sync_work(self.plugin.feature_store.get_recent_ai_review_logs, session_id, _limit(50), passed)
        names = await self._session_names(row["session_id"] for row in rows)
        return json_response({"items": rows, "session_names": names})

    async def approve_expression_review_log(self, review_log_id: str):
        try:
            result = await run_sync_work(self.plugin.feature_store.approve_expression_review_log, review_log_id)
        except ValueError as exc:
            return error_response(str(exc))
        if global_config.expression.use_vector_expression:
            await self.plugin.expression_vector_service.sync_expressions([result["data"]])
        return json_response(result)

    async def expression_vector_spaces(self):
        service = self.plugin.expression_vector_service
        result = await service.list_vector_spaces()
        result["progress"] = await run_sync_work(service.index.get_history_backfill_progress, index_path=service.index_path)
        return json_response(result)

    async def delete_expression_vector_space(self):
        payload = await request.json(default={})
        try:
            result = await self.plugin.expression_vector_service.delete_vector_space(payload["space_id"])
        except (KeyError, ValueError) as exc:
            return error_response(str(exc))
        return json_response(result)

    async def review_stats(self):
        stats = await run_sync_work(self.plugin.feature_store.expression_stats)
        return json_response(stats)

    async def review_list(self):
        query = request.query
        limit = max(1, min(query.get("page_size", 20, type=int), _MAX_LIMIT))
        offset = max(0, query.get("page", 1, type=int) - 1) * limit
        status = query.get("filter_type", "unchecked")
        order = query.get("order", "latest")
        if status not in ("all", "unchecked", "passed") or order not in ("latest", "random"):
            return error_response("不支持的审核筛选或排序方式")
        excluded = [int(i) for i in query.get("exclude_ids", "").split(",") if i.isdecimal()]
        rows, total = await run_sync_work(
            self.plugin.feature_store.all_expressions, session_id=query.get("chat_id", ""), limit=limit,
            review_filter=status, search=query.get("search", "").strip(), offset=offset, with_total=True,
            order=order, exclude_ids=excluded,
        )
        names = await self._session_names(row["session_id"] for row in rows)
        return json_response({"items": rows, "total": total, "session_names": names})

    async def batch_review_expressions(self):
        payload = await request.json(default={})
        items = payload.get("items")
        if not isinstance(items, list) or not items or not all(
            isinstance(item, dict) and type(item.get("id")) is int and isinstance(item.get("approved"), bool)
            and isinstance(item.get("require_unchecked", False), bool) for item in items
        ):
            return error_response("请提供待审核的表达方式 ID 和审核结论")
        result = await run_sync_work(self.plugin.feature_store.batch_review_expressions, items)
        return json_response(result)

    async def list_expressions(self):
        session_id = request.query.get("session_id", "")
        # `review_filter` 对齐上游 `apply_expression_list_review_filter()`：
        # all / user_checked / unchecked，其余取值按 all 处理。筛选放后端做，
        # 页面不必再用另一套条件二次过滤，两处口径不会跑偏。
        review_filter = request.query.get("review_filter", "")
        store = self.plugin.feature_store
        limit = _limit()
        offset = max(0, request.query.get("offset", 0, type=int))
        rows, total = await asyncio.to_thread(
            store.all_expressions,
            limit=limit,
            session_id=session_id,
            review_filter=review_filter if review_filter in ("user_checked", "unchecked") else "all",
            search=request.query.get("search", "").strip(),
            offset=offset,
            with_total=True,
        )
        sessions = await asyncio.to_thread(store.session_ids)
        return json_response(
            {
                "items": [
                    {
                        "id": r["id"],
                        "session_id": r["session_id"],
                        "situation": r["situation"],
                        "style": r["style"],
                        "checked": bool(r["checked"]),
                        "modified_by": r["modified_by"],
                        "weight": r["weight"],
                        "use_count": r["use_count"],
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ],
                "sessions": sessions,
                "session_names": await self._session_names(sessions),
                "has_more": offset + len(rows) < total,
                "total": total,
                "stats": await asyncio.to_thread(store.expression_stats),
            }
        )

    async def check_expressions(self):
        payload = await request.json(default={})
        ids = payload.get("ids")
        if not isinstance(ids, list) or not ids:
            return error_response("缺少 ids")
        checked = bool(payload.get("checked", True))
        changed = self.plugin.feature_store.set_expression_checked(
            [int(i) for i in ids], checked
        )
        return json_response({"changed": changed, "checked": checked})

    async def delete_expressions(self):
        payload = await request.json(default={})
        ids = payload.get("ids")
        if not isinstance(ids, list) or not ids:
            return error_response("缺少 ids")
        removed = self.plugin.feature_store.delete_expressions([int(i) for i in ids])
        return json_response({"removed": removed})

    async def list_jargons(self):
        # `status` 对应上游 `jargon_status`：confirmed / not_jargon / manual /
        # complete，空串表示不限。不传就让页面拿到全部，翻未判定的候选时不会
        # 被藏掉。
        status = request.query.get("status", "")
        store = self.plugin.feature_store
        limit = _limit()
        offset = max(0, request.query.get("offset", 0, type=int))
        rows, total = await asyncio.to_thread(
            store.all_jargons,
            limit=limit,
            session_id=request.query.get("session_id", ""),
            status=status,
            search=request.query.get("search", "").strip(),
            offset=offset,
            with_total=True,
        )
        sessions = await asyncio.to_thread(store.session_ids)
        return json_response(
            {
                "items": [
                    {
                        "id": r["id"],
                        "content": r["content"],
                        "meaning": r["meaning"],
                        "count": r["count"],
                        # 对齐上游 `jargon_to_dict()`：`is_jargon` 是三态可空列，
                        # `None` 表示还没推断过，不能折成 `False` 混进「无黑话」。
                        "is_jargon": None
                        if r["is_jargon"] is None
                        else bool(r["is_jargon"]),
                        # 标了黑话但释义为空是历史遗留，对外报 `is_jargon=False`
                        # 并单独标记，页面才好把它归到「无黑话」而不是当成
                        # 已确认条目。
                        "is_legacy_empty_meaning": bool(r["is_jargon"])
                        and not str(r["meaning"] or "").strip(),
                        "created_by": r["created_by"],
                        "is_complete": bool(r["is_complete"]),
                        "is_global": bool(r["is_global"]),
                        "session_ids": store.jargon_session_ids(r),
                        "created_timestamp": r["created_timestamp"],
                        "updated_timestamp": r["updated_timestamp"],
                    }
                    for r in rows
                ],
                "stats": await asyncio.to_thread(store.jargon_stats),
                "sessions": sessions,
                "session_names": await self._session_names(sessions),
                "has_more": offset + len(rows) < total,
                "total": total,
            }
        )

    async def update_jargon(self):
        payload = await request.json(default={})
        jargon_id = payload.get("id")
        meaning = payload.get("meaning")
        if jargon_id is None or not isinstance(meaning, str):
            return error_response("缺少 id 或 meaning")
        created_by = payload.get("created_by")
        if created_by not in (None, "manual", "ai"):
            return error_response("created_by 只接受 manual 或 ai")
        is_jargon = payload.get("is_jargon")
        if is_jargon is not None and not isinstance(is_jargon, bool):
            return error_response("is_jargon 只接受布尔值")
        # 不传该字段时不能传 `None`：`is_jargon` 本身可空，`None` 是「尚未判定」
        # 这一有效状态，与「本次不改」不同。调用方没给就整段省掉这个关键字。
        kwargs = {"created_by": created_by}
        if "is_global" in payload:
            if not isinstance(payload["is_global"], bool):
                return error_response("is_global 只接受布尔值")
            kwargs["is_global"] = payload["is_global"]
        if "is_jargon" in payload:
            kwargs["is_jargon"] = is_jargon
        row = self.plugin.feature_store.update_jargon(
            int(jargon_id), meaning, **kwargs
        )
        if row is None:
            return error_response("黑话不存在", status_code=404)
        return json_response(
            {
                "id": row["id"],
                "meaning": row["meaning"],
                "is_jargon": bool(row["is_jargon"]),
                "created_by": row["created_by"],
            }
        )

    async def set_jargon_status(self):
        """批量标记为黑话 / 无黑话，对齐上游 `batch_set_jargon_status()`。"""
        payload = await request.json(default={})
        ids = payload.get("ids")
        is_jargon = payload.get("is_jargon")
        if not isinstance(ids, list) or not ids:
            return error_response("缺少 ids")
        if not isinstance(is_jargon, bool):
            return error_response("is_jargon 只接受布尔值")
        changed = self.plugin.feature_store.set_jargon_status(
            [int(i) for i in ids], is_jargon
        )
        return json_response({"changed": changed, "is_jargon": is_jargon})

    async def delete_jargons(self):
        payload = await request.json(default={})
        ids = payload.get("ids")
        if not isinstance(ids, list) or not ids:
            return error_response("缺少 ids")
        removed = self.plugin.feature_store.delete_jargons([int(i) for i in ids])
        return json_response({"removed": removed})

    # ========== 记忆 ==========

    async def list_paragraphs(self):
        page = await self._query_memory_records("""
            SELECT hash, chat_id, content, source, access_count, created_at, updated_at
            FROM scoped_paragraphs WHERE is_deleted=0 AND (:chat_id='' OR chat_id=:chat_id)
              AND (:source IS NULL OR source=:source)
              AND (:keyword='' OR instr(lower(content),lower(:keyword)) OR instr(hash,lower(:keyword)))
            ORDER BY created_at DESC, hash, chat_id
        """, include_vectors=True)
        page["chats"] = await self.plugin.memory_service.chat_ids()
        return json_response(page)

    async def list_profiles(self):
        page = await self._query_memory_records("""
            SELECT i.user_id person_id, a.stream_id chat_id, i.canonical_name name,
                   COALESCE(o.override_text,s.profile_text) profile, COALESCE(s.profile_text,'') auto_profile_text,
                   COALESCE(json_array_length(s.evidence_ids_json),0) evidence_count,
                   o.person_id IS NOT NULL is_override, COALESCE(o.updated_at,s.updated_at) updated_at
            FROM (SELECT person_id FROM person_profile_snapshots UNION SELECT person_id FROM person_profile_overrides) ids
            JOIN person_identities i ON i.person_id=ids.person_id
            JOIN person_profile_active_persons a ON a.person_id=i.person_id AND a.stream_id=(
                SELECT stream_id FROM person_profile_active_persons WHERE person_id=i.person_id
                  AND (:chat_id='' OR stream_id=:chat_id) ORDER BY last_seen_at DESC,stream_id LIMIT 1)
            LEFT JOIN person_profile_snapshots s ON s.person_id=ids.person_id AND s.profile_version=(
                SELECT MAX(profile_version) FROM person_profile_snapshots WHERE person_id=ids.person_id)
            LEFT JOIN person_profile_overrides o ON o.person_id=ids.person_id
            WHERE (:keyword='' OR instr(lower(name),lower(:keyword)) OR instr(lower(profile),lower(:keyword))
                   OR instr(i.user_id,:keyword))
            ORDER BY updated_at DESC, ids.person_id
        """)
        for row in page["items"]:
            row["is_override"] = bool(row["is_override"])
        return json_response(page)

    async def _maintenance_profile(self, person_id: str, chat_id: Optional[str], action: str, **params: Any):
        """人物管理必须使用页面选中的会话，不通过同名人物推断归属。"""
        if not chat_id or not person_id:
            return error_response("缺少会话或人物 ID")
        identity = get_person_id(chat_id, person_id)
        async with self.plugin.memory_service.use_kernel() as kernel:
            result = await kernel.memory_profile_admin(action=action, person_id=identity, chat_id=chat_id, **params)
        if not result["success"] and action != "delete_override":
            return error_response(result.get("error") or "人物画像操作失败")
        result.pop("raw_profile", None)
        if action == "correct_evidence":
            result.pop("refreshed_profile", None)
            result["refreshed_evidence"].pop("raw_profile", None)
        result.update(person_id=person_id, chat_id=chat_id, profile_chat_id=chat_id)
        if action == "delete_override":
            result["cleared"] = result["deleted"]
        elif action == "set_override":
            result.update(content=result["override"]["override_text"], is_override=True)
        return json_response(result)

    async def profile_evidence(self, person_id: str):
        return await self._maintenance_profile(
            person_id, request.query.get("chat_id"), "evidence", limit=_limit(12),
            force_refresh=request.query.get("force_refresh", "").lower() in {"1", "true", "yes"},
        )

    async def correct_profile_evidence(self, person_id: str):
        payload = await request.json(default={})
        if not isinstance(payload, dict):
            return error_response("请求体必须是对象")
        evidence_type = payload.get("evidence_type")
        digest = payload.get("hash") or payload.get("evidence_hash")
        if not isinstance(evidence_type, str) or not isinstance(digest, str):
            return error_response("缺少 evidence_type 或 hash")
        limit = payload.get("limit", 12)
        if type(limit) is not int or not 1 <= limit <= 100:
            return error_response("证据数量必须为 1 到 100 之间的整数")
        refresh = payload.get("refresh", True)
        if not isinstance(refresh, bool):
            return error_response("refresh 必须为布尔值")
        return await self._maintenance_profile(
            person_id, payload.get("chat_id", request.query.get("chat_id")), "correct_evidence",
            evidence_type=evidence_type, hash=digest, reason=payload.get("reason"),
            requested_by="webui", limit=limit, refresh=refresh,
        )

    async def profile_aliases(self, person_id: str):
        return await self._maintenance_profile(person_id, request.query.get("chat_id"), "get_aliases")

    async def set_profile_aliases(self, person_id: str):
        payload = await request.json(default={})
        if not isinstance(payload, dict) or not isinstance(payload.get("aliases"), list):
            return error_response("aliases 必须是字符串列表")
        return await self._maintenance_profile(
            person_id, payload.get("chat_id", request.query.get("chat_id")), "set_aliases",
            aliases=payload["aliases"], updated_by="webui", source="webui",
        )

    async def delete_profile_aliases(self, person_id: str):
        payload = await request.json(default={})
        if not isinstance(payload, dict):
            return error_response("请求体必须是对象")
        return await self._maintenance_profile(
            person_id, payload.get("chat_id", request.query.get("chat_id")), "delete_aliases"
        )

    async def _query_memory_records(self, sql: str, *, include_vectors: bool = False, **params: Any) -> Dict[str, Any]:
        """按 WebUI 选定的会话和关键词读取一页，查询错误交给宿主报告。"""
        limit = _limit()
        params.update(
            chat_id=request.query.get("chat_id", ""),
            keyword=request.query.get("query", request.query.get("keyword", "")).strip(),
            source=request.query.get("source"),
            limit=limit + 1,
            offset=max(0, request.query.get("offset", 0, type=int)),
        )
        scope = PARAGRAPH_SCOPE_CTE + """
            , episode_owners AS (
                SELECT episode_id AS hash, title, summary AS content, source, created_at, updated_at,
                       event_time_start AS time_start, event_time_end AS time_end, paragraph_count,
                       CASE WHEN source LIKE 'chat_summary:%' THEN substr(source,14)
                            WHEN source LIKE 'tool:%' THEN substr(source,6) ELSE '' END AS chat_id
                FROM episodes
            ), scoped_episodes AS (
                SELECT * FROM episode_owners e WHERE e.chat_id='' OR e.paragraph_count=(
                    SELECT COUNT(*) FROM episode_paragraphs ep JOIN scoped_paragraphs p ON ep.paragraph_hash=p.hash
                    WHERE ep.episode_id=e.hash AND p.chat_id=e.chat_id AND p.is_deleted=0
                )
            )
        """
        async with self.plugin.memory_service.use_kernel() as kernel:
            rows = await run_sync_work(
                kernel.metadata_store.query, scope + sql + " LIMIT :limit OFFSET :offset", params
            )
            if include_vectors:
                vectors = kernel._paragraph_store()
                for row in rows:
                    row["has_vector"] = vectors is not None and row["hash"] in vectors
        return {"items": rows[:limit], "has_more": len(rows) > limit}

    async def search_memory_records(self):
        """按更新时间合并段落、实体、关系和情节，类型筛选在分页之前生效。"""
        queries = {
            "paragraph": """
                SELECT 'paragraph' AS type, hash, chat_id, '' AS title, content, source,
                       updated_at FROM scoped_paragraphs WHERE is_deleted = 0
            """,
            "entity": """
                SELECT 'entity' AS type, e.hash, p.chat_id, e.name AS title,
                       '出现 ' || SUM(pe.mention_count) || ' 次' AS content, '' AS source,
                       MAX(p.created_at) AS updated_at FROM entities e
                JOIN paragraph_entities pe ON e.hash=pe.entity_hash
                JOIN scoped_paragraphs p ON p.hash=pe.paragraph_hash
                WHERE e.is_deleted=0 AND p.is_deleted=0
                  AND (p.binding IS NULL OR e.hash IN (SELECT value FROM json_each(p.binding,'$.dedup_entity_hashes')))
                GROUP BY e.hash,p.chat_id
            """,
            "relation": """
                SELECT DISTINCT 'relation' AS type, hash, chat_id, subject AS title,
                       predicate || ' → ' || object AS content, '' AS source,
                       created_at AS updated_at FROM scoped_relations WHERE is_inactive = 0
            """,
            "episode": """
                SELECT 'episode' AS type, hash, chat_id, title, content, source,
                       created_at AS updated_at FROM scoped_episodes
            """,
        }
        types = request.query.get("types", "").strip()
        selected = list(dict.fromkeys(types.split(","))) if types else list(queries)
        if not set(selected).issubset(queries):
            return error_response("不支持的记忆类型", status_code=400)
        union = " UNION ALL ".join(queries[key] for key in selected)
        return json_response(await self._query_memory_records(f"""
            SELECT * FROM ({union})
            WHERE (:chat_id = '' OR chat_id = :chat_id)
              AND (:source IS NULL OR source = :source)
              AND (:keyword = '' OR instr(lower(title), lower(:keyword))
                   OR instr(lower(content), lower(:keyword)) OR instr(lower(source), lower(:keyword))
                   OR instr(hash, lower(:keyword)))
            ORDER BY updated_at DESC, type, hash, chat_id
        """))

    async def get_memory_graph(self):
        """按会话取有向边，支撑段落只能来自该边所在会话。"""
        return json_response(await self._query_memory_records(
            """
            SELECT r.hash, r.chat_id, r.subject, r.predicate, r.object, r.confidence,
                   r.retention_strength, r.is_inactive, r.created_at,
                   r.evidence_hash AS source_paragraph, r.evidence
            FROM scoped_relations r
            WHERE (:chat_id = '' OR r.chat_id = :chat_id)
              AND (:include_inactive OR r.is_inactive = 0)
              AND (:node = '' OR r.subject = :node OR r.object = :node)
              AND (:keyword = '' OR instr(lower(r.subject), lower(:keyword))
                   OR instr(lower(r.predicate), lower(:keyword)) OR instr(lower(r.object), lower(:keyword)))
            ORDER BY r.confidence DESC, r.retention_strength DESC, r.created_at DESC, r.hash
            """,
            node=request.query.get("node", ""),
            include_inactive=request.query.get("include_inactive", "") == "true",
        ))

    async def list_memory_episodes(self):
        return json_response(await self._query_memory_records("""
            SELECT hash, chat_id, title, content, paragraph_count, source, time_start, time_end, created_at
            FROM scoped_episodes WHERE (:chat_id = '' OR chat_id = :chat_id)
              AND (:source IS NULL OR source = :source)
              AND (:keyword = '' OR instr(lower(title), lower(:keyword))
                   OR instr(lower(content), lower(:keyword)))
            ORDER BY created_at DESC, hash
        """))

    async def list_memory_sources(self):
        return json_response(await self._query_memory_records("""
            SELECT chat_id, source, SUM(paragraph) AS paragraphs, SUM(episode) AS episodes,
                   MAX(created_at) AS latest_at FROM (
                SELECT chat_id, source, created_at, 1 AS paragraph, 0 AS episode
                FROM scoped_paragraphs WHERE is_deleted = 0
                UNION ALL
                SELECT chat_id, source, created_at, 0, 1 FROM scoped_episodes
            ) WHERE (:chat_id = '' OR chat_id = :chat_id) AND instr(lower(source), lower(:keyword))
            GROUP BY chat_id, source ORDER BY latest_at DESC, chat_id, source
        """))

    async def get_memory_timeline(self):
        """按写入、更新和删除时间展示事件，删除事件只保留时间和标识。"""
        return json_response(await self._query_memory_records(
            """
            SELECT * FROM (
                SELECT 'paragraph_created' AS type, hash, chat_id, source, content,
                       created_at AS occurred_at FROM scoped_paragraphs WHERE is_deleted = 0
                UNION ALL
                SELECT 'paragraph_updated', hash, chat_id, source, content, updated_at
                FROM scoped_paragraphs WHERE is_deleted = 0 AND updated_at > created_at + 1
                UNION ALL
                SELECT 'paragraph_deleted', hash, chat_id, source, '', deleted_at
                FROM scoped_paragraphs WHERE is_deleted = 1 AND deleted_at IS NOT NULL
                UNION ALL
                SELECT 'episode_created', hash, chat_id, source, title || char(10) || content,
                       created_at FROM scoped_episodes
            ) WHERE (:chat_id = '' OR chat_id = :chat_id)
              AND (:time_start IS NULL OR occurred_at >= :time_start)
              AND (:time_end IS NULL OR occurred_at <= :time_end)
              AND instr(lower(content), lower(:keyword))
            ORDER BY occurred_at DESC, type, hash
            """,
            time_start=request.query.get("time_start", None, type=float),
            time_end=request.query.get("time_end", None, type=float),
        ))

    async def set_profile_override(self):
        """写入或撤销人物画像的人工覆盖。

        对齐上游 `memory_profile_admin` 的 `set_override` / `delete_override`：
        写入后这条画像不再被自动刷新改写，撤回后恢复自动维护。`content` 传空串
        等同于撤销。
        """
        payload = await request.json(default={})
        person_id = str(payload.get("person_id") or "").strip()
        chat_id = str(payload.get("chat_id") or "").strip()
        if not person_id:
            return error_response("缺少 person_id")
        content = str(payload.get("content") or "").strip()
        return await self._maintenance_profile(
            person_id, chat_id, "set_override" if content else "delete_override",
            override_text=content, updated_by="webui", source="webui",
        )

    async def list_groups(self):
        groups = await run_sync_work(sharing_group_service.list_groups)
        ids = self.plugin.memory_scope.session_ids
        for group in groups:
            group["resolved_ids"] = sorted(sharing_group_service.resolved_members(group, ids))
        return json_response({"data": groups, "capabilities": sharing_group_service.CAPABILITIES})

    async def save_group(self, group_id: Optional[str] = None):
        try:
            data = sharing_group_service.GroupInput.model_validate(await request.json(default={}))
            if group_id and data.revision is None:
                return error_response("更新相通组必须提供 revision")
            group = await run_sync_work(sharing_group_service.save_group, data, group_id)
        except KeyError:
            return error_response("相通组不存在")
        except ValueError as exc:
            return error_response(str(exc))
        return json_response(group)

    async def delete_group(self, group_id: str):
        revision = request.query.get("revision", type=int)
        if not revision or revision < 1:
            return error_response("删除相通组必须提供 revision")
        try:
            await run_sync_work(sharing_group_service.delete_group, group_id, revision)
        except KeyError:
            return error_response("相通组不存在")
        except ValueError as exc:
            return error_response(str(exc))
        return json_response({"success": True})

    async def memory_admin(self):
        payload = await request.json(default={})
        action = payload.get("action")
        service = self.plugin.memory_service
        if action in {
            "retract", "restore", "rollback", "rebuild_all_vectors", "paragraph_backfill_once",
            "retry_image_jobs", "discard_image_jobs",
        }:
            if payload.get("confirmed") is not True:
                return error_response("请确认维护操作")
        if action == "image_jobs":
            jobs = await run_sync_work(self.plugin.image_writeback.list_jobs, "failed", 100)
            if jobs["items"]:
                names = await self._session_names(item["session_id"] for item in jobs["items"])
                for item in jobs["items"]:
                    item["session_name"] = names[item["session_id"]]
            return json_response(jobs)
        if action in {"retry_image_jobs", "discard_image_jobs"}:
            journal = await run_sync_work(ImageWritebackJournal, self.plugin.data_dir / "image_writeback.sqlite3")
            operation = journal.retry_failed if action == "retry_image_jobs" else journal.discard_failed
            return json_response({"success": True, "count": await run_sync_work(operation)})
        if action == "facts":
            async with service.use_kernel() as kernel:
                rows = await run_sync_work(kernel.metadata_store.query, """
                    SELECT claim_id, scope_id, status, authority, value_text, stability FROM fact_claims
                    WHERE scope_type='person' AND status IN ('active','retracted')
                    ORDER BY updated_at DESC LIMIT 100""")
            return json_response({"items": rows})
        if action in {"retract", "restore"}:
            result = await service.fact_admin(action=action, claim_id=payload.get("claim_id"), reason="webui")
        elif action == "feedback":
            result = await service.feedback_admin(action="list", limit=100)
        elif action == "rollback":
            task_id = payload.get("task_id")
            if type(task_id) is not int or task_id < 1:
                return error_response("无效反馈任务")
            result = await service.feedback_admin(action=action, task_id=task_id, requested_by="webui", reason="手动撤销")
        elif action in {"rebuild_all_vectors", "preview"}:
            result = await service.runtime_admin(action="rebuild_all_vectors", dry_run=action == "preview")
        elif action == "paragraph_backfill_once":
            result = await service.runtime_admin(action=action, limit=50)
        elif action == "runtime":
            config = await service.runtime_admin(action="get_config")
            if not config.get("success"):
                return error_response(config.get("error", "运行状态查询失败"))
            stats = await service.memory_stats()
            async with service.use_kernel() as kernel:
                tasks = {name: "已停止" if task.done() else "运行中" for name, task in kernel._background_tasks.items()}
            return json_response({
                "后台任务": tasks,
                "当前向量维度": config.get("embedding_dimension"), "已有向量维度": config.get("stored_vector_dimension"),
                "需要重建": config.get("vector_rebuild_required"), "说明": config.get("vector_rebuild_message"),
                **{k: v for k, v in stats.items() if any(t in k for t in ("pending", "queue", "task", "backfill"))},
            })
        else:
            return error_response("不支持的记忆管理操作")
        if not result.get("success"):
            return error_response(result.get("error") or result.get("detail") or "操作失败")
        return json_response(result)

    async def memory_stats(self):
        async with self.plugin.memory_service.use_kernel() as kernel:
            stats = await run_sync_work(kernel.memory_stats)
            rows = await run_sync_work(kernel.metadata_store.query, """
                SELECT (SELECT COUNT(*) FROM entities WHERE is_deleted=0) AS entities,
                       (SELECT COUNT(*) FROM relations WHERE is_inactive=1) AS inactive_relations,
                       (SELECT COUNT(*) FROM (SELECT person_id FROM person_profile_snapshots
                          UNION SELECT person_id FROM person_profile_overrides)) AS person_profiles
            """)
            stats.update(rows[0])
            vectors = kernel._paragraph_store()
            stats["vectorized"] = vectors.num_vectors if vectors is not None else 0
        stats["episodes_recent"] = min(stats["episodes"], 20)
        stats["session_names"] = await self._session_names(await self.plugin.memory_service.chat_ids())
        return json_response(stats)

    async def delete_memory(self):
        payload = await request.json(default={})
        hashes = payload.get("hashes")
        if not isinstance(hashes, list) or not hashes:
            return error_response("缺少 hashes")
        chat_id = str(payload.get("chat_id") or "").strip()
        async with self.plugin.memory_service.use_kernel() as kernel:
            result = await kernel.memory_delete_admin(
                action="execute", mode="paragraph", requested_by="webui",
                selector={"hashes": hashes, "chat_id": chat_id},
            )
        if not result["success"]:
            return error_response(result.get("error") or "未找到待删除的段落")
        return json_response({"removed": result["deleted_paragraph_count"], "operation_id": result["operation_id"]})
