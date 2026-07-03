"""
message.memory
==============

面向软件维护智能体的 C-DIC + AFM 混合上下文记忆管理器。

设计边界：
1. 新建对话就是白纸：所有槽位、压缩与路由只在当前 session_id 内生效。
2. UI 历史只读 raw_dialogues：这里保存 100% 原始 user/assistant 对白。
3. 主模型发射只走 session_slots：这里保存真实 embedding、代码锚点与 Markdown 压缩存根。
4. 语义软分数只使用通义千问真实 Embedding；失败时返回空向量，不使用随机/哈希伪向量。
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from pymongo import ASCENDING, MongoClient
    from pymongo.collection import Collection
except Exception:  # pragma: no cover - pymongo 不是运行 UI 的硬依赖
    ASCENDING = 1
    MongoClient = None
    Collection = Any

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - openai SDK 缺失时保留本地 fallback
    OpenAI = None

from config.settings import ConfigManager


class Fidelity(Enum):
    """AFM 在发射 Prompt 前动态分配的三档保真度。"""

    FULL = 1
    COMPRESSED = 2
    PLACEHOLDER = 3


@dataclass
class HistoricMessage:
    """槽位内部的一条不可篡改历史消息。

    注意：content_raw 是原件；content_compressed 是后台生成的一手 Markdown 压缩件。
    AFM 只在构造 Prompt 时临时选择 fidelity，不会覆盖原始历史。
    """

    turn_id: int
    role: str
    content_raw: str
    content_compressed: str = ""
    dense_vector: List[float] = field(default_factory=list)
    code_anchors: Dict[str, List[str]] = field(default_factory=lambda: {"files": [], "entities": []})
    fidelity: Fidelity = Fidelity.FULL


@dataclass
class MemorySlot:
    """C-DIC 主题槽位：同一代码资产主题的消息队列进入同一个槽。"""

    slot_id: str
    messages: List[HistoricMessage] = field(default_factory=list)
    slot_anchors: Dict[str, List[str]] = field(default_factory=lambda: {"files": [], "entities": []})
    last_accessed_turn: int = 0


class HybridContextManager:
    """MongoDB + Qwen Embedding + C-DIC 槽位隔离 + AFM 动态退化的核心类。"""

    DEFAULT_SESSION_ID = "default_session"

    @staticmethod
    def user_database_name(user_id: str) -> str:
        """为每个用户生成稳定、合法、不可互相猜撞的 MongoDB 数据库名。"""
        raw = str(user_id or "default_user").strip() or "default_user"
        readable = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_").lower()[:24] or "user"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"aiagent_user_{readable}_{digest}"

    FILE_PATTERN = re.compile(
        r"(?<![\w.-])(?:[\w.-]+[/\\])*[\w.-]+\."
        r"(?:py|pyw|js|jsx|ts|tsx|go|java|kt|rs|cpp|cc|cxx|c|h|hpp|cs|php|rb|swift|json|yaml|yml|toml|xml|html|css|scss|sql|md|txt)"
        r"(?![\w.-])",
        re.IGNORECASE,
    )
    CODE_BLOCK_PATTERN = re.compile(r"```[a-zA-Z0-9_+.-]*\s*\n([\s\S]*?)```", re.MULTILINE)
    ENTITY_PATTERN = re.compile(
        r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
        r"|\b(?:class|def|function|interface|async\s+def)\s+([A-Za-z_][A-Za-z0-9_]*)",
        re.IGNORECASE,
    )
    TRACE_PATTERN = re.compile(
        r"\b(Traceback|Exception|Error|NullPointerException|TypeError|ValueError|RuntimeError|ImportError)\b",
        re.IGNORECASE,
    )
    HARD_COMMAND_PATTERN = re.compile(
        r"(绝对不能|必须始终|生产环境死命令|死命令|不可删除|永远不要|禁止|必须保留|must never|never remove|do not delete)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        mongo_uri: Optional[str] = None,
        db_name: str = "aiagent",
        user_id: str = "default_user",
        project_id: str = "default_project",
        activation_threshold: float = 0.6,
        hard_code_bonus: float = 0.6,
        token_budget: int = 12000,
        qwen_base_url: Optional[str] = None,
        qwen_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-v3",
        render_model: str = "qwen-plus",
        request_timeout: float = 20.0,
    ):
        config = ConfigManager.load()
        self.user_id = user_id
        self.project_id = project_id
        self.activation_threshold = activation_threshold
        self.hard_code_bonus = hard_code_bonus
        self.token_budget = token_budget
        self.embedding_model = embedding_model
        self.render_model = render_model
        self.request_timeout = request_timeout

        self.qwen_base_url = qwen_base_url or config.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.qwen_api_key = qwen_api_key or config.get("api_key") or os.getenv("QWEN_API_KEY", "")
        # 每个用户一个独立 MongoDB 数据库。为了兼容旧调用，传入默认的
        # "aiagent" 时不再使用公共库，而是自动映射为 aiagent_user_<hash>。
        # 注册/认证信息另存在 aiagent_auth.users，由 UI 登录模块负责写入。
        self.db_name = self.user_database_name(user_id) if db_name in {"", "aiagent", None} else db_name
        self.qwen_client = None
        if OpenAI is not None and self.qwen_api_key and self.qwen_api_key != "your-api-key-here":
            self.qwen_client = OpenAI(api_key=self.qwen_api_key, base_url=self.qwen_base_url, timeout=request_timeout)

        self.mongo_uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://localhost:27017")
        self.mongo_available = False
        self.mongo = None
        self.db = None
        self.raw_dialogues: Optional[Collection] = None
        self.session_slots: Optional[Collection] = None
        self.users: Optional[Collection] = None

        # MongoDB 不可用时使用内存降级，保证桌面程序不会因为数据库缺失而闪退。
        self._memory_slots: Dict[str, Dict[str, dict]] = {}
        self._raw_dialogues_fallback: List[dict] = []
        self.turns: List[dict] = []

        if MongoClient is not None:
            try:
                self.mongo = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=1200)
                self.mongo.admin.command("ping")
                self.db = self.mongo[self.db_name]
                self.raw_dialogues = self.db["raw_dialogues"]
                self.session_slots = self.db["session_slots"]
                self.users = self.db["users"]
                self.mongo_available = True
                self._ensure_indexes()
            except Exception:
                self.mongo = None
                self.db = None
                self.raw_dialogues = None
                self.session_slots = None
                self.users = None

    # ------------------------------------------------------------------
    # 会话与 UI 原始历史
    # ------------------------------------------------------------------
    def _ensure_indexes(self) -> None:
        """为 user_id/project_id/session_id 建索引，实现多租户物理隔离查询。"""
        assert self.raw_dialogues is not None and self.session_slots is not None
        self.raw_dialogues.create_index(
            [("user_id", ASCENDING), ("project_id", ASCENDING), ("session_id", ASCENDING), ("turn_id", ASCENDING)]
        )
        self.session_slots.create_index(
            [("user_id", ASCENDING), ("project_id", ASCENDING), ("session_id", ASCENDING), ("slot_id", ASCENDING)],
            unique=True,
        )
        if self.users is not None:
            self.users.create_index([("user_id", ASCENDING)], unique=True)
        self.db["profile"].update_one(
            {"user_id": self.user_id},
            {"$setOnInsert": {"user_id": self.user_id, "db_name": self.db_name, "created_at": time.time()}},
            upsert=True,
        )

    def _scope(self, session_id: str) -> dict:
        """所有 Mongo 读写都强制带上三元隔离键，避免跨用户、跨项目、跨会话串记忆。"""
        return {"user_id": self.user_id, "project_id": self.project_id, "session_id": session_id}

    def start_new_session(self, session_id: str) -> None:
        """新建对话即白纸：清空当前 session 的原始历史和槽位记忆。"""
        if self.mongo_available and self.raw_dialogues is not None and self.session_slots is not None:
            self.raw_dialogues.delete_many(self._scope(session_id))
            self.session_slots.delete_many(self._scope(session_id))
        self._memory_slots.pop(session_id, None)
        self._raw_dialogues_fallback = [d for d in self._raw_dialogues_fallback if not self._doc_in_scope(d, session_id)]
        self.turns.clear()

    def fetch_raw_dialogues_for_ui(self, session_id: str) -> List[dict]:
        """UI 历史唯一入口：只从 raw_dialogues 拉取 100% 原始无损对白。"""
        if self.mongo_available and self.raw_dialogues is not None:
            return list(
                self.raw_dialogues.find(self._scope(session_id), {"_id": 0}).sort(
                    [("turn_id", ASCENDING), ("order", ASCENDING)]
                )
            )
        return sorted(
            [d for d in self._raw_dialogues_fallback if self._doc_in_scope(d, session_id)],
            key=lambda d: (d.get("turn_id", 0), d.get("order", 0)),
        )

    def fetch_turns_for_ui(self, session_id: str) -> List[dict]:
        """将 raw_dialogues 的 user/assistant 原文重新配对为 UI 轮次。"""
        rows = self.fetch_raw_dialogues_for_ui(session_id)
        turns: Dict[int, dict] = {}
        for row in rows:
            turn = turns.setdefault(int(row.get("turn_id", 0)), {"turn_id": row.get("turn_id", 0), "user": "", "assistant": ""})
            if row.get("role") == "user":
                turn["user"] = row.get("content_raw", "")
            elif row.get("role") == "assistant":
                turn["assistant"] = row.get("content_raw", "")
        return [turns[k] for k in sorted(turns)]

    def list_sessions_for_ui(self) -> List[dict]:
        """列出当前 user/project 下所有历史会话，供 UI 新建对话后仍可回看旧对话。

        返回结构包含 session_id、title、turn_count、updated_at。这里仍只读取 raw_dialogues，
        因而不会把压缩记忆或隐藏 Prompt 暴露给 UI。
        """
        if self.mongo_available and self.raw_dialogues is not None:
            pipeline = [
                {"$match": {"user_id": self.user_id, "project_id": self.project_id}},
                {"$sort": {"created_at": 1, "turn_id": 1, "order": 1}},
                {
                    "$group": {
                        "_id": "$session_id",
                        "first_user": {
                            "$first": {
                                "$cond": [{"$eq": ["$role", "user"]}, "$content_raw", ""]
                            }
                        },
                        "updated_at": {"$max": "$created_at"},
                        "turn_ids": {"$addToSet": "$turn_id"},
                    }
                },
                {"$sort": {"updated_at": -1}},
            ]
            sessions = []
            for row in self.raw_dialogues.aggregate(pipeline):
                title = str(row.get("first_user") or "").replace("\n", " ").strip() or "空白对话"
                sessions.append(
                    {
                        "session_id": row.get("_id", ""),
                        "title": title[:40] + ("..." if len(title) > 40 else ""),
                        "turn_count": len(row.get("turn_ids", [])),
                        "updated_at": row.get("updated_at", 0),
                    }
                )
            return sessions

        grouped: Dict[str, dict] = {}
        for row in self._raw_dialogues_fallback:
            if row.get("user_id") != self.user_id or row.get("project_id") != self.project_id:
                continue
            sid = row.get("session_id", self.DEFAULT_SESSION_ID)
            item = grouped.setdefault(sid, {"session_id": sid, "title": "", "turn_ids": set(), "updated_at": 0})
            item["updated_at"] = max(item["updated_at"], row.get("created_at", 0))
            item["turn_ids"].add(row.get("turn_id", 0))
            if not item["title"] and row.get("role") == "user":
                item["title"] = str(row.get("content_raw", "")).replace("\n", " ").strip()
        result = []
        for item in grouped.values():
            title = item["title"] or "空白对话"
            result.append(
                {
                    "session_id": item["session_id"],
                    "title": title[:40] + ("..." if len(title) > 40 else ""),
                    "turn_count": len(item["turn_ids"]),
                    "updated_at": item["updated_at"],
                }
            )
        return sorted(result, key=lambda x: x.get("updated_at", 0), reverse=True)

    def _doc_in_scope(self, doc: dict, session_id: str) -> bool:
        return doc.get("user_id") == self.user_id and doc.get("project_id") == self.project_id and doc.get("session_id") == session_id

    # ------------------------------------------------------------------
    # 特征提取：代码资产标签与真实 Embedding
    # ------------------------------------------------------------------
    def extract_code_features(self, text: str) -> Dict[str, List[str]]:
        """特征提取：提取 files/entities/errors，并标记 Markdown 代码块。

        files/entities 是 C-DIC 硬路由边界，优先级高于普通语义近似。
        """
        text = str(text or "")
        code_blocks = self.CODE_BLOCK_PATTERN.findall(text)
        files = self._unique(self._normalize_path(m.group(0)) for m in self.FILE_PATTERN.finditer(text))
        entities: List[str] = []
        for source in [text] + code_blocks:
            for match in self.ENTITY_PATTERN.finditer(source):
                entity = match.group(1) or match.group(0)
                if not self.FILE_PATTERN.fullmatch(entity):
                    entities.append(entity)
        errors = self._unique(m.group(1) for m in self.TRACE_PATTERN.finditer(text))
        return {
            "files": files,
            "entities": self._unique(entities),
            "errors": errors,
            "has_code_block": bool(code_blocks),
        }

    def get_qwen_embedding(self, text: str) -> List[float]:
        """调用通义千问官方 OpenAI-compatible Embedding API 获取真实语义向量。

        核心底线：API 失败时返回 []，软分数自然为 0；绝不使用随机数或哈希向量伪装语义。
        """
        text = str(text or "").strip()
        if not text or self.qwen_client is None:
            return []
        try:
            response = self.qwen_client.embeddings.create(model=self.embedding_model, input=text)
            return [float(x) for x in response.data[0].embedding]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # 混合检索：C-DIC 双通道槽位寻址
    # ------------------------------------------------------------------
    def route_and_activate_slots(self, session_id: str, current_query: str) -> List[dict]:
        """混合检索：用真实语义软分数 + 代码资产硬分数激活相关槽位。"""
        query_vector = self.get_qwen_embedding(current_query)
        query_anchors = self.extract_code_features(current_query)
        scored: List[Tuple[float, dict]] = []

        for slot in self._load_slot_docs(session_id):
            recent_vectors = [m.get("dense_vector", []) for m in slot.get("messages", [])[-5:] if m.get("dense_vector")]
            avg_vector = self._average_vectors(recent_vectors)

            # 软分数：当前 query embedding 与槽位最近消息平均 embedding 做余弦相似度。
            soft_score = self._cosine_similarity(query_vector, avg_vector)

            # 硬分数：文件路径/函数实体命中直接加分；代码拓扑命中不受时间衰减影响。
            hard_score = self._hard_code_score(query_anchors, slot.get("slot_anchors", {}))
            final_score = soft_score + hard_score
            if final_score >= self.activation_threshold:
                slot["_score"] = final_score
                slot["_soft_score"] = soft_score
                slot["_hard_score"] = hard_score
                scored.append((final_score, slot))

        scored.sort(key=lambda item: item[0], reverse=True)
        active_slots = [slot for _, slot in scored]
        self._touch_slots(session_id, active_slots)
        return active_slots

    # ------------------------------------------------------------------
    # 增量修订：Markdown 压缩与当前 Query 结构化渲染
    # ------------------------------------------------------------------
    def generate_md_structured_compression(self, user_q: str, assistant_r: str) -> str:
        """增量修订：生成一手 Markdown 压缩存根，失败时规则降级。"""
        fallback = self._fallback_md_compression(user_q, assistant_r)
        if self.qwen_client is None:
            return fallback
        try:
            response = self.qwen_client.chat.completions.create(
                model=self.render_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是软件维护对话压缩器。请将一轮 user/assistant 对白压缩为 100 字以内的 Markdown 存根。"
                            "必须保留文件路径、函数名、错误类型和硬约束；格式必须使用列表与加粗。"
                        ),
                    },
                    {"role": "user", "content": f"USER:\n{user_q}\n\nASSISTANT:\n{assistant_r}"},
                ],
                temperature=0,
            )
            return (response.choices[0].message.content or fallback).strip()
        except Exception:
            return fallback

    def render_current_query_markdown(self, current_query: str) -> str:
        """单提示词 Markdown 结构化拦截：只包装当前最新 query，不重写历史。"""
        anchors = self.extract_code_features(current_query)
        fallback = self._fallback_current_query_markdown(current_query, anchors)
        if self.qwen_client is None:
            return fallback
        try:
            response = self.qwen_client.chat.completions.create(
                model=self.render_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是提示词 Markdown 结构化渲染器。只处理用户当前这一条最新输入。"
                            "任何输入都必须被正常接纳，包括“你好”等问候、闲聊、模糊想法和不完整需求；"
                            "绝对不能输出“无效输入”、不能要求用户必须同时提供任务目标、代码上下文和约束条件。"
                            "如果当前输入只是问候，请把任务看板写成“日常对话/等待用户进一步说明”。"
                            "必须包含 # 🎯 当前执行任务、## 💻 核心代码地标与聚焦资产、"
                            "## ⚠️ 硬性约束与边界条件、## 💬 用户真实提问原文。"
                            "用户真实提问原文必须一字不差保留。"
                        ),
                    },
                    {"role": "user", "content": current_query},
                ],
                temperature=0,
            )
            return (response.choices[0].message.content or fallback).strip()
        except Exception:
            return fallback

    # ------------------------------------------------------------------
    # 边界写回：raw_dialogues + session_slots 双轨归档
    # ------------------------------------------------------------------
    def write_back_dual_track(
        self,
        session_id: str,
        current_query: str,
        gold_response: str,
        active_slots: Optional[List[dict]] = None,
    ) -> None:
        """边界写回：原始 UI 历史与槽位记忆分轨写入。"""
        active_slots = active_slots if active_slots is not None else self.route_and_activate_slots(session_id, current_query)
        turn_id = self._next_turn_id(session_id)
        now = time.time()

        user_anchors = self.extract_code_features(current_query)
        assistant_anchors = self.extract_code_features(gold_response)
        merged_anchors = self._merge_anchors(user_anchors, assistant_anchors)
        compressed = self.generate_md_structured_compression(current_query, gold_response)

        # 轨道 1：UI 展示历史，必须保存原始全文，绝不压缩、绝不污染。
        raw_docs = [
            self._raw_doc(session_id, turn_id, 0, "user", current_query, now),
            self._raw_doc(session_id, turn_id, 1, "assistant", gold_response, now),
        ]
        if self.mongo_available and self.raw_dialogues is not None:
            self.raw_dialogues.insert_many(raw_docs)
        else:
            self._raw_dialogues_fallback.extend(raw_docs)

        # 轨道 2：主模型发射记忆，保存原文、压缩存根、真实向量与代码锚点。
        messages = [
            self._slot_msg(turn_id, "user", current_query, compressed, self.get_qwen_embedding(current_query), user_anchors, now),
            self._slot_msg(turn_id, "assistant", gold_response, compressed, self.get_qwen_embedding(gold_response), assistant_anchors, now),
        ]

        # 分支 A：当前代码资产仍在激活槽位边界内，追加到已有槽位。
        if active_slots and not self._has_boundary_conflict(active_slots, merged_anchors):
            for slot in active_slots:
                self._push_messages_to_slot(session_id, slot["slot_id"], messages, merged_anchors, turn_id, now)
            return

        # 分支 B：无激活槽或出现全新模块边界，开辟新槽，防止不同模块混压。
        slot_doc = {
            **self._scope(session_id),
            "slot_id": str(uuid.uuid4()),
            "slot_anchors": merged_anchors,
            "messages": messages,
            "last_accessed_turn": turn_id,
            "created_at": now,
            "updated_at": now,
        }
        self._insert_slot_doc(session_id, slot_doc)

    # ------------------------------------------------------------------
    # AFM：槽内消息多保真度动态退化
    # ------------------------------------------------------------------
    def build_afm_messages(
        self,
        session_id: str,
        current_query: str,
        active_slots: List[dict],
        token_budget: Optional[int] = None,
    ) -> List[dict]:
        """AFM 打包：评分、贪婪配额指派、全局时间线重排。"""
        token_budget = int(token_budget or self.token_budget)
        query_vector = self.get_qwen_embedding(current_query)
        query_anchors = self.extract_code_features(current_query)
        active_ids = {slot["slot_id"] for slot in active_slots}

        candidates: List[dict] = []
        seen = set()
        for slot in active_slots:
            for msg in slot.get("messages", []):
                key = (msg.get("turn_id"), msg.get("role"), msg.get("content_raw"))
                if key in seen:
                    continue
                seen.add(key)
                msg = dict(msg)
                msg["_slot_active"] = slot.get("slot_id") in active_ids
                candidates.append(msg)

        scored = [(self._afm_score(msg, query_vector, query_anchors, session_id), msg) for msg in candidates]
        scored.sort(key=lambda item: item[0], reverse=True)

        used = 0
        assigned: List[dict] = []
        for score, msg in scored:
            raw = msg.get("content_raw", "")
            comp = msg.get("content_compressed", "") or self._fallback_message_stub(msg)
            placeholder = self._placeholder(msg)
            raw_cost = self.estimate_tokens(raw)
            comp_cost = self.estimate_tokens(comp)
            ph_cost = self.estimate_tokens(placeholder)

            # 贪婪指派：高分消息优先拿 FULL；预算不足或分数中等则降为 COMPRESSED。
            if score >= 0.52 and used + raw_cost <= token_budget:
                msg["_fidelity"] = Fidelity.FULL
                msg["_rendered"] = raw
                used += raw_cost
            elif score >= 0.25 and used + comp_cost <= token_budget:
                msg["_fidelity"] = Fidelity.COMPRESSED
                msg["_rendered"] = comp
                used += comp_cost
            else:
                # 墓碑保留时间线与代码资产，不让模型误以为历史不存在。
                msg["_fidelity"] = Fidelity.PLACEHOLDER
                msg["_rendered"] = placeholder
                if used + ph_cost <= token_budget:
                    used += ph_cost
            assigned.append(msg)

        # 时间线重组：脱离槽位排序，严格按全局 turn_id 正序回放，避免多槽激活造成叙事错乱。
        assigned.sort(key=lambda m: (int(m.get("turn_id", 0)), 0 if m.get("role") == "user" else 1))
        return [{"role": msg.get("role", "user"), "content": msg["_rendered"]} for msg in assigned]

    # ------------------------------------------------------------------
    # 数据访问与工具函数
    # ------------------------------------------------------------------
    def _load_slot_docs(self, session_id: str) -> List[dict]:
        if self.mongo_available and self.session_slots is not None:
            return list(self.session_slots.find(self._scope(session_id), {"_id": 0}))
        return list(self._memory_slots.get(session_id, {}).values())

    def _insert_slot_doc(self, session_id: str, slot_doc: dict) -> None:
        if self.mongo_available and self.session_slots is not None:
            self.session_slots.insert_one(slot_doc)
        else:
            self._memory_slots.setdefault(session_id, {})[slot_doc["slot_id"]] = slot_doc

    def _push_messages_to_slot(self, session_id: str, slot_id: str, messages: List[dict], anchors: dict, turn_id: int, now: float) -> None:
        if self.mongo_available and self.session_slots is not None:
            self.session_slots.update_one(
                {**self._scope(session_id), "slot_id": slot_id},
                {
                    "$push": {"messages": {"$each": messages}},
                    "$set": {"last_accessed_turn": turn_id, "updated_at": now},
                    "$addToSet": {
                        "slot_anchors.files": {"$each": anchors.get("files", [])},
                        "slot_anchors.entities": {"$each": anchors.get("entities", [])},
                        "slot_anchors.errors": {"$each": anchors.get("errors", [])},
                    },
                },
            )
        else:
            slot = self._memory_slots.setdefault(session_id, {})[slot_id]
            slot["messages"].extend(messages)
            slot["slot_anchors"] = self._merge_anchors(slot.get("slot_anchors", {}), anchors)
            slot["last_accessed_turn"] = turn_id
            slot["updated_at"] = now

    def _touch_slots(self, session_id: str, slots: List[dict]) -> None:
        if not slots:
            return
        now = time.time()
        last_turn = self._last_turn_id(session_id)
        for slot in slots:
            slot["last_accessed_turn"] = last_turn
            slot["updated_at"] = now
            if self.mongo_available and self.session_slots is not None:
                self.session_slots.update_one(
                    {**self._scope(session_id), "slot_id": slot["slot_id"]},
                    {"$set": {"last_accessed_turn": last_turn, "updated_at": now}},
                )

    def _next_turn_id(self, session_id: str) -> int:
        return self._last_turn_id(session_id) + 1

    def _last_turn_id(self, session_id: str) -> int:
        if self.mongo_available and self.raw_dialogues is not None:
            doc = self.raw_dialogues.find_one(self._scope(session_id), sort=[("turn_id", -1)])
            return int(doc["turn_id"]) if doc else 0
        turns = [d.get("turn_id", 0) for d in self._raw_dialogues_fallback if self._doc_in_scope(d, session_id)]
        return max(turns) if turns else 0

    def _afm_score(self, msg: dict, query_vector: List[float], query_anchors: dict, session_id: str) -> float:
        """AFM 多因子公式：
        Score = 槽位激活 0.4 + 真实语义相关 0.3 + 时间衰减 0.1 + 硬命令 0.2。
        """
        slot_active = 1.0 if msg.get("_slot_active") else 0.0
        semantic = self._cosine_similarity(query_vector, msg.get("dense_vector", []))
        age = max(0, self._last_turn_id(session_id) - int(msg.get("turn_id", 0)))
        time_score = math.exp(-0.08 * age)
        hard_command = 1.0 if self.HARD_COMMAND_PATTERN.search(msg.get("content_raw", "")) else 0.0
        code_match = min(1.0, self._hard_code_score(query_anchors, msg.get("code_anchors", {})))
        # 代码资产命中参与语义相关修正，让同文件/同函数的历史更不容易被降级。
        semantic_or_code = max(semantic, code_match)
        return slot_active * 0.4 + semantic_or_code * 0.3 + time_score * 0.1 + hard_command * 0.2

    def _hard_code_score(self, left: dict, right: dict) -> float:
        score = 0.0
        if set(left.get("files", [])) & set(right.get("files", [])):
            score += self.hard_code_bonus
        if set(left.get("entities", [])) & set(right.get("entities", [])):
            score += self.hard_code_bonus * 0.6
        if set(left.get("errors", [])) & set(right.get("errors", [])):
            score += self.hard_code_bonus * 0.4
        return score

    def _has_boundary_conflict(self, active_slots: List[dict], anchors: dict) -> bool:
        new_files = set(anchors.get("files", []))
        if not new_files:
            return False
        new_modules = {self._module_root(path) for path in new_files}
        active_files = set()
        for slot in active_slots:
            active_files.update(slot.get("slot_anchors", {}).get("files", []))
        active_modules = {self._module_root(path) for path in active_files}
        return bool(active_modules and new_modules and new_modules.isdisjoint(active_modules))

    def _placeholder(self, msg: dict) -> str:
        anchors = msg.get("code_anchors", {})
        files = ", ".join(anchors.get("files", [])) or "未标注文件"
        return f"[⏳ 历史技术存根: 轮次 {msg.get('turn_id')} 讨论了 {files}，已被策略性隐藏]"

    def _fallback_message_stub(self, msg: dict) -> str:
        anchors = msg.get("code_anchors", {})
        return f"- **涉及资产**: {', '.join(anchors.get('files', [])) or '无'}\n- **摘要**: {str(msg.get('content_raw', ''))[:120]}"

    def _fallback_md_compression(self, user_q: str, assistant_r: str) -> str:
        anchors = self._merge_anchors(self.extract_code_features(user_q), self.extract_code_features(assistant_r))
        return (
            f"- **涉及资产**: {', '.join(anchors.get('files', [])) or '无'}\n"
            f"- **关键实体**: {', '.join(anchors.get('entities', [])) or '无'}\n"
            f"- **核心结论**: {(user_q + ' ' + assistant_r)[:90]}"
        )

    def _fallback_current_query_markdown(self, query: str, anchors: dict) -> str:
        hard = "；".join(self.HARD_COMMAND_PATTERN.findall(query)) or "无显式硬约束"
        task = query[:160] if query.strip() else "日常对话/等待用户进一步说明"
        if query.strip() in {"你好", "您好", "hello", "hi", "嗨"}:
            task = "日常问候：友好回应用户，并询问是否需要继续处理项目、代码或其他问题"
        return (
            "# 🎯 当前执行任务\n"
            f"{task}\n\n"
            "## 💻 核心代码地标与聚焦资产\n"
            f"- **文件**: {', '.join(anchors.get('files', [])) or '未显式指定'}\n"
            f"- **实体**: {', '.join(anchors.get('entities', [])) or '未显式指定'}\n"
            f"- **错误**: {', '.join(anchors.get('errors', [])) or '未显式指定'}\n\n"
            "## ⚠️ 硬性约束与边界条件\n"
            f"- {hard}\n"
            "- 不得因为缺少代码路径、代码片段或约束条件而拒绝对话；若信息不足，应自然追问或正常闲聊。\n\n"
            "## 💬 用户真实提问原文\n"
            f"{query}"
        )

    def _raw_doc(self, session_id: str, turn_id: int, order: int, role: str, content: str, now: float) -> dict:
        return {**self._scope(session_id), "turn_id": turn_id, "order": order, "role": role, "content_raw": content, "created_at": now}

    def _slot_msg(self, turn_id: int, role: str, raw: str, compressed: str, vector: List[float], anchors: dict, now: float) -> dict:
        return {
            "turn_id": turn_id,
            "role": role,
            "content_raw": raw,
            "content_compressed": compressed,
            "dense_vector": vector,
            "code_anchors": anchors,
            "created_at": now,
        }

    @staticmethod
    def estimate_tokens(text: str) -> int:
        # 粗估：中英文混合按 2 字符约 1 token，足够用于桌面端预算防抖。
        return max(1, math.ceil(len(str(text or "")) / 2))

    @staticmethod
    def _cosine_similarity(left: List[float], right: List[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    @staticmethod
    def _average_vectors(vectors: List[List[float]]) -> List[float]:
        if not vectors:
            return []
        dim = len(vectors[0])
        avg = [0.0] * dim
        count = 0
        for vector in vectors:
            if len(vector) != dim:
                continue
            count += 1
            for i, value in enumerate(vector):
                avg[i] += value
        return [value / count for value in avg] if count else []

    @classmethod
    def _merge_anchors(cls, left: dict, right: dict) -> dict:
        return {
            "files": cls._unique(list(left.get("files", [])) + list(right.get("files", []))),
            "entities": cls._unique(list(left.get("entities", [])) + list(right.get("entities", []))),
            "errors": cls._unique(list(left.get("errors", [])) + list(right.get("errors", []))),
            "has_code_block": bool(left.get("has_code_block") or right.get("has_code_block")),
        }

    @staticmethod
    def _normalize_path(path: str) -> str:
        return str(path or "").replace("\\", "/").strip("`'\".,;:()[]{}<>")

    @staticmethod
    def _module_root(path: str) -> str:
        parts = [p for p in HybridContextManager._normalize_path(path).split("/") if p]
        return "/".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "")

    @staticmethod
    def _unique(items: Iterable[Any]) -> List[str]:
        result, seen = [], set()
        for item in items:
            value = str(item or "").strip()
            if value and value not in seen:
                seen.add(value)
                result.append(value)
        return result

    # ------------------------------------------------------------------
    # 兼容旧 UI / orchestrator 的轻量接口
    # ------------------------------------------------------------------
    def add_turn(self, user_text: str, assistant_text: str, session_id: str = DEFAULT_SESSION_ID) -> None:
        self.write_back_dual_track(session_id, user_text, assistant_text)
        self.turns = self.fetch_turns_for_ui(session_id)

    def build_history_messages(self, current_query: str = "", session_id: str = DEFAULT_SESSION_ID) -> List[dict]:
        active = self.route_and_activate_slots(session_id, current_query)
        return self.build_afm_messages(session_id, current_query, active, self.token_budget)

    def as_legacy_messages(self) -> List[dict]:
        messages: List[dict] = []
        for turn in self.turns:
            if turn.get("user"):
                messages.append({"role": "user", "content": turn["user"]})
            if turn.get("assistant"):
                messages.append({"role": "assistant", "content": turn["assistant"]})
        return messages


ConversationMemory = HybridContextManager
