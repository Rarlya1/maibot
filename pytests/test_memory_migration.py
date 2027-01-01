"""人工构造旧版会话库，验证转换、独占写入和失败回滚。"""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from PIL import Image
from tempfile import TemporaryDirectory
from unittest import TestCase
import sqlite3

from maibot.scripts.migrate_maibot_memory import migrate
from maibot.src.A_memorix.core.runtime.runtime_writer_lock import RuntimeWriterLock
from maibot.src.A_memorix.core.storage.metadata_store import MetadataStore
from maibot.src.A_memorix.core.utils.memory_scope import PARAGRAPH_SCOPE_CTE
from maibot.src.person_info.reset_session_profiles import reset_session_profiles


class LegacyMigrationTest(TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.target = self.root / "a-memorix"
        self.old = self.root / "memory.db"
        self.cache = self.root / "cache"
        self.cache.mkdir()
        image = BytesIO()
        Image.new("RGB", (16, 16), "green").save(image, "PNG")
        data = image.getvalue()
        self.digest = sha256(data).hexdigest()
        (self.cache / "cached.png").write_bytes(data)
        with closing(sqlite3.connect(self.old)) as db:
            db.executescript("""
                CREATE TABLE paragraphs(hash,chat_id,content,created_at,source_type,source,
                    is_deleted DEFAULT 0,metadata DEFAULT '{}',updated_at DEFAULT 10,word_count DEFAULT 1,
                    is_permanent DEFAULT 0,last_accessed,access_count DEFAULT 0,expires_at);
                INSERT INTO paragraphs(hash,chat_id,content,created_at,source_type,source) VALUES
                    ('one','A','去杭州',1,'chat','chat'),('two','B','去杭州',1,'chat','chat'),
                    ('summary','A','[出行] 杭州旅游',3,'chat_summary','chat_summary:A');
                CREATE TABLE episodes(hash,chat_id,title,content,source,time_start,time_end,message_count,created_at,is_deleted);
                INSERT INTO episodes VALUES ('ep','A','出行','杭州旅游','chat_summary:A',1,2,1,3,0);
                CREATE TABLE entities(name,chat_id,created_at,appearance_count,is_deleted);
                INSERT INTO entities VALUES ('杭州','A',1,1,0),('杭州','B',1,1,0);
                CREATE TABLE relations(source_paragraph);
                CREATE TABLE person_profiles(chat_id,person_id,name,content,is_override,auto_content,created_at,updated_at);
                INSERT INTO person_profiles VALUES ('A','1','同名','手工',1,'自动',1,2),('B','1','同名','乙',0,'',1,2);
                CREATE TABLE person_profile_aliases(person_id);
                CREATE TABLE image_assets(asset_id,content_hash,storage_key,mime_type,byte_size,width,height,status,created_at,updated_at);
                CREATE TABLE image_occurrences(occurrence_id);
                CREATE TABLE image_memory_links(link_id);
                CREATE TABLE image_observations(observation_id);
                CREATE TABLE image_description_compensations(occurrence_id);
                CREATE TABLE image_pending_descriptions(content_hash);
            """)
            db.executemany("INSERT INTO image_assets VALUES (?,?,?,'image/png',?,16,16,'active',1,1)",
                           [(key, key, key + ".png", len(data)) for key in (self.digest, "a" * 64)])
            db.commit()

    def test_scoped_conversion(self) -> None:
        before = self.old.read_bytes()
        result = migrate(self.root, self.target, self.cache)
        self.assertEqual((result["paragraphs"], result["entities"], result["episode_paragraphs"]), (2, 1, 1))
        self.assertEqual((result["image_files"], result["missing_files"]), (1, 1))
        self.assertEqual(self.old.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "非空"):
            migrate(self.root, self.target)
        with closing(MetadataStore(self.target / "metadata")) as store:
            store.connect()
            rows = store.query(PARAGRAPH_SCOPE_CTE + "SELECT chat_id FROM scoped_paragraphs WHERE content='去杭州'")
            self.assertCountEqual([r["chat_id"] for r in rows], ["A", "B"])
            self.assertEqual(store.get_summary_checkpoint_count("A"), 1)
            self.assertEqual(store.get_summary_checkpoint_count("B"), 0)
            self.assertEqual(store.get_person_profile_override('["A","1"]')["override_text"], "手工")
            self.assertEqual(store.get_latest_person_profile_snapshot('["B","1"]')["profile_text"], "乙")
            self.assertEqual(store.get_image_asset("a" * 64)["status"], "missing")

    def test_session_profile_reset_is_explicit_and_preserves_platform_profiles(self) -> None:
        migrate(self.root, self.target, self.cache)
        old = '["Mock:GroupMessage:A","11"]'
        with closing(sqlite3.connect(self.root / "MaiBot.db")) as db:
            db.execute("CREATE TABLE person_info(person_id,platform)")
            db.execute("INSERT INTO person_info VALUES (?,?)", (old, "Mock:GroupMessage:A"))
            db.commit()
        with closing(MetadataStore(self.target / "metadata")) as store:
            store.connect()
            store.upsert_person_profile_snapshot(old, "旧画像")
            store.upsert_person_profile_snapshot('["Mock","11"]', "新画像")
            count = store.count_paragraphs()
        self.assertEqual(reset_session_profiles(self.target), {})
        request = self.target / ".reset-session-profiles"
        request.touch()
        lock = RuntimeWriterLock(self.target / ".a_memorix_runtime_writer.lock")
        lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "已有活动写者"):
                reset_session_profiles(self.target)
        finally:
            lock.release()
        self.assertTrue(request.exists())
        result = reset_session_profiles(self.target)
        self.assertEqual(result["person_profile_snapshots"], 1)
        self.assertEqual(result["people.person_info"], 1)
        self.assertFalse(request.exists())
        with closing(MetadataStore(self.target / "metadata")) as store:
            store.connect()
            self.assertEqual(store.count_paragraphs(), count)
            self.assertIsNone(store.get_latest_person_profile_snapshot(old))
            self.assertEqual(store.get_latest_person_profile_snapshot('["Mock","11"]')["profile_text"], "新画像")

    def test_lock_and_transaction_rollback(self) -> None:
        lock = RuntimeWriterLock(self.target / ".a_memorix_runtime_writer.lock")
        lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "已有活动写者"):
                migrate(self.root, self.target)
        finally:
            lock.release()
        with closing(sqlite3.connect(self.old)) as db:
            db.execute("UPDATE image_assets SET storage_key='invalid.png'")
            db.commit()
        with self.assertRaisesRegex(ValueError, "图片标识"):
            migrate(self.root, self.target, self.cache)
        self.assertFalse(list((self.target / "images/assets").iterdir()))
        with closing(MetadataStore(self.target / "metadata")) as store:
            store.connect()
            for table in ("paragraphs", "episodes", "external_memory_refs", "person_identities", "image_assets"):
                self.assertEqual(store.query(f"SELECT * FROM {table}"), [])
