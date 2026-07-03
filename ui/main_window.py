from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QFileSystemModel, QFont, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from message.builder import build_and_send_to_main_llm
from message.memory import HybridContextManager
from message.parser import CodePatchParser, ParsedPatch


APP_DIR = Path(os.getcwd())
AUTH_FILE = APP_DIR / ".aiagent_auth.json"
USERS_FILE = APP_DIR / ".aiagent_users.json"
RESOURCES_DIR = APP_DIR / "resources"
DEFAULT_PROJECT = "default_project"


@dataclass
class SessionItem:
    session_id: str
    title: str
    turn_count: int = 0
    updated_at: float = 0


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_users(users: dict) -> None:
    USERS_FILE.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")


def _hash_password(password: str, salt: str) -> str:
    try:
        salt_bytes = bytes.fromhex(salt)
    except Exception:
        salt_bytes = b""
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 120_000)
    return digest.hex()


def _mongodb_users_collection():
    try:
        from pymongo import MongoClient

        client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"), serverSelectionTimeoutMS=1200)
        client.admin.command("ping")
        collection = client["aiagent_auth"]["users"]
        collection.create_index("user_id", unique=True)
        return collection
    except Exception:
        return None


def _load_user_record(user_id: str) -> Optional[dict]:
    collection = _mongodb_users_collection()
    if collection is not None:
        doc = collection.find_one({"user_id": user_id}, {"_id": 0})
        if doc:
            return doc
    return _load_users().get(user_id)


def _has_any_registered_user() -> bool:
    collection = _mongodb_users_collection()
    if collection is not None and collection.find_one({}, {"_id": 1}):
        return True
    return bool(_load_users())


def _save_user_record(user_id: str, salt: str, password_hash: str) -> None:
    user_db = HybridContextManager.user_database_name(user_id)
    record = {
        "user_id": user_id,
        "salt": salt,
        "password_hash": password_hash,
        "user_db": user_db,
        "created_at": time.time(),
    }
    collection = _mongodb_users_collection()
    if collection is not None:
        collection.update_one(
            {"user_id": user_id},
            {"$setOnInsert": record},
            upsert=True,
        )
        # 注册时主动初始化该用户的专属数据库与索引。
        HybridContextManager(user_id=user_id, project_id=DEFAULT_PROJECT)

    # 本地 JSON 只作为离线兜底，真实业务数据以 MongoDB aiagent.users 为准。
    users = _load_users()
    users[user_id] = {"salt": salt, "password_hash": password_hash, "user_db": user_db}
    _save_users(users)


class LoginDialog(QDialog):
    """启动时的登录/注册卡片。

    这是本地单机账号体系，不把密码明文写入磁盘：
    - .aiagent_users.json 保存 user_id -> salt + password_hash。
    - .aiagent_auth.json 保存当前登录态和项目状态。
    - 将来接真实后端时，只需要替换 accept_login/register_user 的校验与写入。
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("登录 AI Agent")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.user_id = ""
        self.is_register_mode = not _has_any_registered_user()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 28, 28, 28)
        root.setSpacing(16)

        title = QLabel("AI 研发舱")
        title.setObjectName("loginTitle")
        subtitle = QLabel("使用账号和密码登录。新用户可切换到注册模式创建本地账号。")
        subtitle.setWordWrap(True)
        subtitle.setObjectName("mutedText")

        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("例如: alice / default_user")
        self.user_input.setText("default_user")
        self.user_input.returnPressed.connect(self.accept_login)

        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("密码")
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_input.returnPressed.connect(self.accept_login)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorText")
        self.error_label.setWordWrap(True)

        self.action_btn = QPushButton()
        self.action_btn.setObjectName("primaryButton")
        self.action_btn.clicked.connect(self.accept_login)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setObjectName("secondaryButton")
        self.toggle_btn.clicked.connect(self.toggle_mode)
        self._sync_mode_text()

        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(self.user_input)
        root.addWidget(self.password_input)
        root.addWidget(self.error_label)
        root.addWidget(self.action_btn)
        root.addWidget(self.toggle_btn)

    def _sync_mode_text(self) -> None:
        if self.is_register_mode:
            self.action_btn.setText("注册并进入")
            self.toggle_btn.setText("已有账号，去登录")
        else:
            self.action_btn.setText("登录")
            self.toggle_btn.setText("没有账号，去注册")

    def toggle_mode(self) -> None:
        self.is_register_mode = not self.is_register_mode
        self.error_label.clear()
        self._sync_mode_text()

    def accept_login(self) -> None:
        user_id = self.user_input.text().strip()
        password = self.password_input.text()
        if not user_id or not password:
            self.error_label.setText("请输入用户 ID 和密码。")
            return
        if self.is_register_mode:
            if _load_user_record(user_id):
                self.error_label.setText("该用户已存在，请切换到登录模式。")
                return
            salt = secrets.token_hex(16)
            _save_user_record(user_id, salt, _hash_password(password, salt))
        else:
            users = _load_users()
            user = _load_user_record(user_id)
            # 兼容旧版本：如果本地还没有用户库，但已有 auth token，允许第一次用任意密码补建账号。
            if user is None and not users:
                salt = secrets.token_hex(16)
                _save_user_record(user_id, salt, _hash_password(password, salt))
            elif user is None or _hash_password(password, user.get("salt", "")) != user.get("password_hash"):
                self.error_label.setText("用户不存在或密码错误。")
                return
        self.user_id = user_id
        AUTH_FILE.write_text(json.dumps({"user_id": user_id}, ensure_ascii=False, indent=2), encoding="utf-8")
        self.accept()


class SendBridge(QObject):
    """后台发送线程与 PyQt 主线程之间的信号桥。

    这里不再使用 QThread + moveToThread 的组合，原因是主窗口关闭、线程对象回收、
    SDK 内部异常同时发生时，Qt 的对象生命周期很容易变得脆弱。普通 Python 线程
    负责耗时网络调用，结果只通过这个 QObject 信号回到 UI 线程，路径更短也更稳。
    """

    finished = pyqtSignal(str, list, str)
    failed = pyqtSignal(str)


class MessageBubble(QFrame):
    """单条聊天气泡：AI 左侧、用户右侧；检测到补丁时显示醒目的操作条。"""

    applyRequested = pyqtSignal(list)

    def __init__(self, role: str, content: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.role = role
        self.content = content
        self.patches: List[ParsedPatch] = CodePatchParser.parse(content) if role == "assistant" else []
        self.setObjectName("assistantBubble" if role == "assistant" else "userBubble")
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        body = QTextEdit()
        body.setReadOnly(True)
        body.setFrameShape(QFrame.Shape.NoFrame)
        body.setAcceptRichText(False)
        body.setPlainText(self.content)
        body.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        body.setMinimumHeight(self._content_height_hint())
        body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        body.setObjectName("bubbleBody")
        layout.addWidget(body)

        if self.patches:
            patch_bar = QFrame()
            patch_bar.setObjectName("patchBar")
            patch_layout = QHBoxLayout(patch_bar)
            patch_layout.setContentsMargins(12, 10, 12, 10)
            patch_layout.setSpacing(10)

            targets = ", ".join(p.target_file for p in self.patches[:3])
            if len(self.patches) > 3:
                targets += f" 等 {len(self.patches)} 个文件"
            label = QLabel(f"检测到可自动修补代码: {targets}")
            label.setObjectName("patchLabel")
            apply_all = QPushButton("应用全部补丁")
            apply_all.setObjectName("applyPatchButton")
            apply_all.clicked.connect(lambda: self.applyRequested.emit(self.patches))

            patch_layout.addWidget(label, 1)
            patch_layout.addWidget(apply_all)
            layout.addWidget(patch_bar)

        if self.role == "assistant":
            self.setMinimumWidth(620)
            self.setMaximumWidth(980)
        else:
            self.setMinimumWidth(260)
            self.setMaximumWidth(680)

    def _content_height_hint(self) -> int:
        lines = max(1, self.content.count("\n") + 1)
        chars = len(self.content)
        if self.role == "assistant":
            return min(760, max(180, lines * 22 + chars // 8))
        return min(360, max(86, lines * 22 + chars // 10))


class MainWindow(QMainWindow):
    """Clay 风格研发舱主窗口。

    关键业务约束：
    - UI 历史只从 raw_dialogues 拉取原始文本。
    - 所有查询和写入都携带 user_id / project_id / session_id。
    - 新建对话只生成新的 session_id，不删除旧会话，因此旧会话仍可在左侧列表查阅。
    - 补丁应用支持单次回复内的多段 [TARGET_FILE] 批量原子覆盖，取消确认弹窗。
    """

    TARGET_FILE_PATTERN = re.compile(r"\[TARGET_FILE\s*:\s*([^\]\r\n]+)\]", re.IGNORECASE)

    def __init__(self):
        super().__init__()
        self.user_id, saved_repo, saved_project = self._load_or_login()
        self.repo_path = saved_repo or str(APP_DIR)
        self.project_id = DEFAULT_PROJECT
        if saved_project:
            self.project_id = saved_project
        elif saved_repo:
            self.project_id = self._project_id_from_path(saved_repo)
        self.session_id = str(uuid.uuid4())
        self.memory_manager = self._make_memory_manager()
        self._send_thread: Optional[threading.Thread] = None
        self._send_bridge = SendBridge(self)
        self._send_bridge.finished.connect(self.on_send_finished)
        self._send_bridge.failed.connect(self.on_send_failed)
        self._pending_query = ""

        self.setWindowTitle("AI Agent 研发舱")
        self.resize(1280, 820)
        self._install_style()
        self._build_ui()
        self._load_projects()
        self.refresh_sessions()
        self.refresh_chat()

    # ------------------------------------------------------------------
    # 登录与多租户上下文
    # ------------------------------------------------------------------
    def _load_or_login(self) -> tuple[str, str, str]:
        if AUTH_FILE.exists():
            try:
                data = json.loads(AUTH_FILE.read_text(encoding="utf-8"))
                user_id = str(data.get("user_id", "")).strip()
                if user_id:
                    return user_id, str(data.get("repo_path", "")).strip(), str(data.get("project_id", "")).strip()
            except Exception:
                pass

        dialog = LoginDialog()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            sys.exit(0)
        return dialog.user_id, "", ""

    def _save_local_state(self) -> None:
        AUTH_FILE.write_text(
            json.dumps(
                {"user_id": self.user_id, "repo_path": self.repo_path, "project_id": self.project_id},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _project_id_from_path(path: str) -> str:
        resolved = Path(path or ".").resolve()
        # 用完整路径作为 project_id，避免两个同名文件夹在 MongoDB 中互相串历史。
        return resolved.as_posix()

    def _make_memory_manager(self) -> HybridContextManager:
        # 不再使用公共 aiagent 数据库；HybridContextManager 会按 user_id 自动路由到用户专属数据库。
        return HybridContextManager(user_id=self.user_id, project_id=self.project_id)

    def _reset_memory_scope(self) -> None:
        self.memory_manager = self._make_memory_manager()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_canvas())
        splitter.setSizes([390, 990])
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("sidebar")
        layout = QVBoxLayout(side)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        brand = QFrame()
        brand.setObjectName("brandHeader")
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(0, 0, 0, 8)
        brand_layout.setSpacing(12)

        logo_label = QLabel()
        logo_label.setObjectName("brandLogo")
        logo_label.setFixedSize(48, 48)
        logo_path = self._find_logo_path()
        if logo_path:
            logo_label.setPixmap(self._rounded_logo_pixmap(logo_path, 48, 12))
        else:
            logo_label.setText("AI")
            logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        brand_title = QLabel("AI Agent\n研发舱")
        brand_title.setObjectName("brandTitle")
        brand_layout.addWidget(logo_label)
        brand_layout.addWidget(brand_title, 1)

        project_label = QLabel("项目空间")
        project_label.setObjectName("sectionLabel")
        self.project_selector = QComboBox()
        self.project_selector.currentTextChanged.connect(self.on_project_changed)

        self.open_project_btn = QPushButton("进入项目文件夹")
        self.open_project_btn.setObjectName("secondaryButton")
        self.open_project_btn.clicked.connect(self.choose_project_folder)

        files_label = QLabel("项目文件")
        files_label.setObjectName("sectionLabel")
        self.file_model = QFileSystemModel(self)
        self.file_model.setRootPath(self.repo_path)
        self.file_tree = QTreeView()
        self.file_tree.setObjectName("fileTree")
        self.file_tree.setModel(self.file_model)
        self.file_tree.setRootIndex(self.file_model.index(self.repo_path))
        self.file_tree.setHeaderHidden(True)
        self.file_tree.setAnimated(True)
        self.file_tree.setIndentation(16)
        self.file_tree.doubleClicked.connect(self.on_file_tree_double_clicked)
        for col in range(1, self.file_model.columnCount()):
            self.file_tree.hideColumn(col)

        self.new_session_btn = QPushButton("+ 新建对话")
        self.new_session_btn.setObjectName("primaryButton")
        self.new_session_btn.clicked.connect(self.new_session)

        sessions_label = QLabel("历史会话")
        sessions_label.setObjectName("sectionLabel")
        self.session_list = QListWidget()
        self.session_list.setObjectName("sessionList")
        self.session_list.itemClicked.connect(self.on_session_clicked)

        user_card = QFrame()
        user_card.setObjectName("userCard")
        user_layout = QVBoxLayout(user_card)
        user_layout.setContentsMargins(14, 14, 14, 14)
        user_layout.setSpacing(8)
        self.user_label = QLabel(f"用户: {self.user_id}")
        self.user_label.setObjectName("userName")
        logout = QPushButton("退出登录")
        logout.setObjectName("secondaryButton")
        logout.clicked.connect(self.logout)
        user_layout.addWidget(self.user_label)
        user_layout.addWidget(logout)

        layout.addWidget(brand)
        layout.addWidget(project_label)
        layout.addWidget(self.project_selector)
        layout.addWidget(self.open_project_btn)
        layout.addWidget(files_label)
        layout.addWidget(self.file_tree, 1)
        layout.addWidget(self.new_session_btn)
        layout.addWidget(sessions_label)
        layout.addWidget(self.session_list, 1)
        layout.addWidget(user_card)
        return side

    @staticmethod
    def _find_logo_path() -> Optional[Path]:
        for name in ("logo.png", "logo.jpg", "logo.jpeg", "logo.webp", "app_logo.png", "brand.png"):
            path = RESOURCES_DIR / name
            if path.exists():
                return path
        return None

    @staticmethod
    def _rounded_logo_pixmap(path: Path, size: int, radius: int) -> QPixmap:
        source = QPixmap(str(path))
        if source.isNull():
            fallback = QPixmap(size, size)
            fallback.fill(Qt.GlobalColor.transparent)
            return fallback
        scaled = source.scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = max(0, (scaled.width() - size) // 2)
        y = max(0, (scaled.height() - size) // 2)
        cropped = scaled.copy(x, y, size, size)

        rounded = QPixmap(size, size)
        rounded.fill(Qt.GlobalColor.transparent)
        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path_obj = QPainterPath()
        path_obj.addRoundedRect(0, 0, size, size, radius, radius)
        painter.setClipPath(path_obj)
        painter.drawPixmap(0, 0, cropped)
        painter.end()
        return rounded

    def _build_canvas(self) -> QWidget:
        canvas = QFrame()
        canvas.setObjectName("canvas")
        layout = QVBoxLayout(canvas)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        top = QFrame()
        top.setObjectName("topBar")
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(16, 12, 16, 12)
        self.status_label = QLabel("MCP 工具链: 就绪")
        self.status_label.setObjectName("statusText")
        self.map_label = QLabel(f"项目: {Path(self.repo_path).name}")
        self.map_label.setObjectName("statusPill")
        top_layout.addWidget(self.status_label)
        top_layout.addStretch(1)
        top_layout.addWidget(self.map_label)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setObjectName("chatScroll")
        self.chat_host = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_host)
        self.chat_layout.setContentsMargins(4, 4, 4, 4)
        self.chat_layout.setSpacing(12)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.chat_host)

        composer = QFrame()
        composer.setObjectName("composer")
        composer_layout = QHBoxLayout(composer)
        composer_layout.setContentsMargins(14, 14, 14, 14)
        composer_layout.setSpacing(12)
        self.input_box = QTextEdit()
        self.input_box.setPlaceholderText("输入任何问题、想法、文件路径或代码片段。对话不会被“无效输入”拦截。")
        self.input_box.setMinimumHeight(86)
        self.input_box.setObjectName("inputBox")
        self.send_btn = QPushButton("发送")
        self.send_btn.setObjectName("primaryButton")
        self.send_btn.clicked.connect(self.send_message)
        composer_layout.addWidget(self.input_box, 1)
        composer_layout.addWidget(self.send_btn)

        layout.addWidget(top)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(composer)
        return canvas

    # ------------------------------------------------------------------
    # 会话与历史
    # ------------------------------------------------------------------
    def _load_projects(self) -> None:
        projects = [self.project_id or DEFAULT_PROJECT]
        try:
            if self.memory_manager.mongo_available and self.memory_manager.raw_dialogues is not None:
                found = self.memory_manager.raw_dialogues.distinct("project_id", {"user_id": self.user_id})
                projects = sorted(set([p for p in found if p] + projects))
        except Exception:
            pass
        self.project_selector.blockSignals(True)
        self.project_selector.clear()
        self.project_selector.addItems(projects)
        self.project_selector.setCurrentText(self.project_id)
        self.project_selector.blockSignals(False)

    def choose_project_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择要进入的软件项目文件夹", self.repo_path)
        if not folder:
            return
        self.repo_path = str(Path(folder).resolve())
        self.project_id = self._project_id_from_path(self.repo_path)
        self.session_id = str(uuid.uuid4())
        self._save_local_state()
        self._reset_memory_scope()

        self.project_selector.blockSignals(True)
        if self.project_selector.findText(self.project_id) < 0:
            self.project_selector.insertItem(0, self.project_id)
        self.project_selector.setCurrentText(self.project_id)
        self.project_selector.blockSignals(False)

        self.refresh_sessions()
        self.refresh_chat()
        self.refresh_file_tree()
        self.map_label.setText(f"项目: {Path(self.repo_path).name}")
        self.status_label.setText(f"已进入项目文件夹: {self.repo_path}")

    def refresh_sessions(self) -> None:
        self.session_list.clear()
        sessions = []
        for item in self.memory_manager.list_sessions_for_ui():
            # 后端会话列表可能会逐步增加字段；UI 只取自己需要的字段，
            # 避免因为多返回 updated_at 等元数据导致主窗口启动失败。
            sessions.append(
                SessionItem(
                    session_id=str(item.get("session_id", "")),
                    title=str(item.get("title", "空白对话")),
                    turn_count=int(item.get("turn_count", 0) or 0),
                    updated_at=float(item.get("updated_at", 0) or 0),
                )
            )
        for session in sessions:
            item = QListWidgetItem(f"{session.title}\n{session.turn_count} 轮")
            item.setData(Qt.ItemDataRole.UserRole, session.session_id)
            self.session_list.addItem(item)

    def refresh_chat(self) -> None:
        self._clear_chat()
        rows = self.memory_manager.fetch_raw_dialogues_for_ui(self.session_id)
        if not rows:
            self._add_empty_state()
            return
        for row in rows:
            self.add_message(row.get("role", "user"), row.get("content_raw", ""))
        self._scroll_to_bottom()

    def _clear_chat(self) -> None:
        while self.chat_layout.count() > 0:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.chat_layout.addStretch(1)

    def _add_empty_state(self) -> None:
        card = QFrame()
        card.setObjectName("emptyState")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(24, 24, 24, 24)
        title = QLabel("新的研发对话")
        title.setObjectName("emptyTitle")
        body = QLabel("可以直接问候、描述想法、贴报错、给文件路径，系统会自然接住对话。")
        body.setWordWrap(True)
        body.setObjectName("mutedText")
        layout.addWidget(title)
        layout.addWidget(body)
        self.chat_layout.insertWidget(0, card)

    def add_message(self, role: str, content: str) -> None:
        bubble = MessageBubble(role, content)
        bubble.applyRequested.connect(self.apply_patches)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        else:
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        insert_at = max(0, self.chat_layout.count() - 1)
        self.chat_layout.insertWidget(insert_at, row)

    def new_session(self) -> None:
        # 新建对话只切换到新的 session_id，绝不删除 raw_dialogues 中的旧会话。
        self.session_id = str(uuid.uuid4())
        self.input_box.clear()
        self.refresh_chat()
        self.status_label.setText(f"已创建独立会话: {self.session_id[:8]}")

    def on_session_clicked(self, item: QListWidgetItem) -> None:
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid:
            self.session_id = sid
            self.refresh_chat()

    def on_project_changed(self, project_id: str) -> None:
        if not project_id or project_id == self.project_id:
            return
        self.project_id = project_id
        # 若 project_id 本身是一个本地路径，则同步 repo_path，让地图、读文件和补丁应用都进入该项目。
        if Path(project_id).exists():
            self.repo_path = str(Path(project_id).resolve())
            self.map_label.setText(f"项目: {Path(self.repo_path).name}")
            self.refresh_file_tree()
        self.session_id = str(uuid.uuid4())
        self._save_local_state()
        self._reset_memory_scope()
        self.refresh_sessions()
        self.refresh_chat()
        self.status_label.setText(f"已切换项目空间: {project_id}")

    def refresh_file_tree(self) -> None:
        if not hasattr(self, "file_model") or not hasattr(self, "file_tree"):
            return
        root_index = self.file_model.setRootPath(self.repo_path)
        self.file_tree.setRootIndex(root_index)
        for col in range(1, self.file_model.columnCount()):
            self.file_tree.hideColumn(col)

    def on_file_tree_double_clicked(self, index) -> None:
        path = Path(self.file_model.filePath(index))
        if path.is_dir():
            self.file_tree.setExpanded(index, not self.file_tree.isExpanded(index))
            return
        try:
            rel = path.resolve().relative_to(Path(self.repo_path).resolve()).as_posix()
        except Exception:
            rel = path.as_posix()
        current = self.input_box.toPlainText().rstrip()
        prefix = "\n" if current else ""
        self.input_box.setPlainText(f"{current}{prefix}请查看文件 `{rel}`。")
        self.input_box.setFocus()

    # ------------------------------------------------------------------
    # 发送与补丁应用
    # ------------------------------------------------------------------
    def send_message(self) -> None:
        query = self.input_box.toPlainText().strip()
        if not query:
            return
        self._pending_query = query
        self.input_box.clear()
        self.add_message("user", query)
        self.status_label.setText("主模型处理中...")
        self.send_btn.setEnabled(False)

        args = (self.session_id, self.user_id, self.project_id, query, self.repo_path)
        self._send_thread = threading.Thread(
            target=self._run_send_task,
            args=args,
            daemon=True,
        )
        self._send_thread.start()
        self._scroll_to_bottom()

    def _run_send_task(self, session_id: str, user_id: str, project_id: str, query: str, repo_path: str) -> None:
        try:
            # 在线程内创建独立 memory manager，避免 Mongo/OpenAI client 在 UI 线程和后台线程之间共享状态。
            memory_manager = HybridContextManager(user_id=user_id, project_id=project_id)
            response_msg, active_slots, _prepared_messages = build_and_send_to_main_llm(
                session_id=session_id,
                user_id=user_id,
                project_id=project_id,
                current_query=query,
                repo_path=repo_path,
                memory_manager=memory_manager,
            )
            content = getattr(response_msg, "content", None) or str(response_msg)
            memory_manager.write_back_dual_track(session_id, query, content, active_slots=active_slots)
            if memory_manager.mongo_available:
                storage_status = f"已保存到 MongoDB: {memory_manager.db_name}.raw_dialogues / session_slots"
            else:
                storage_status = "MongoDB 未连接，本轮仅保存在临时内存 fallback"
            self._send_bridge.finished.emit(content, active_slots, storage_status)
        except BaseException as exc:
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self._write_crash_log(detail)
            self._send_bridge.failed.emit(detail)

    def on_send_finished(self, content: str, active_slots: list, storage_status: str) -> None:
        self.add_message("assistant", content)
        self._reset_memory_scope()
        self.refresh_sessions()
        self.status_label.setText(f"完成。激活记忆槽 {len(active_slots)} 个。{storage_status}")
        self.send_btn.setEnabled(True)
        self._pending_query = ""
        self._scroll_to_bottom()

    def on_send_failed(self, detail: str) -> None:
        # 失败也不阻断对话流，给用户可读错误并保留当前输入历史在界面上。
        msg = "调用失败，但对话没有被拦截。\n\n" + detail[-3000:]
        try:
            # 即使主模型失败，也把这一轮原始对话写入 raw_dialogues，方便用户回看事故现场。
            fallback_manager = HybridContextManager(user_id=self.user_id, project_id=self.project_id)
            fallback_manager.write_back_dual_track(self.session_id, self._pending_query, msg, active_slots=[])
            if fallback_manager.mongo_available:
                msg += f"\n\n[系统] 本轮失败记录已保存到 MongoDB: {fallback_manager.db_name}.raw_dialogues"
            else:
                msg += "\n\n[系统] MongoDB 未连接，本轮失败记录仅在临时内存 fallback 中。"
        except Exception:
            pass
        self.add_message("assistant", msg)
        self._reset_memory_scope()
        self.refresh_sessions()
        self.status_label.setText("主模型调用失败")
        self.send_btn.setEnabled(True)
        self._pending_query = ""
        self._scroll_to_bottom()

    def apply_patches(self, patches: List[ParsedPatch]) -> None:
        if not patches:
            self.status_label.setText("未检测到可应用补丁")
            return
        applied, failed = [], []
        for patch in patches:
            try:
                target = CodePatchParser.resolve_target(self.repo_path, patch.target_file)
                CodePatchParser.apply_patch(str(target), patch.patch_content)
                applied.append(patch.target_file)
            except Exception as exc:
                failed.append(f"{patch.target_file}: {exc}")

        if failed:
            self.status_label.setText(f"补丁部分失败: {len(applied)} 成功 / {len(failed)} 失败")
            self.add_message("assistant", "补丁应用结果:\n成功:\n- " + "\n- ".join(applied or ["无"]) + "\n\n失败:\n- " + "\n- ".join(failed))
        else:
            self.status_label.setText(f"已批量原子应用 {len(applied)} 个补丁")
            self.add_message("assistant", "补丁应用成功:\n- " + "\n- ".join(applied))
        self._scroll_to_bottom()

    def logout(self) -> None:
        try:
            AUTH_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        QMessageBox.information(self, "已退出", "请重新启动应用并登录。")
        QApplication.quit()

    @staticmethod
    def _write_crash_log(detail: str) -> None:
        try:
            log_path = APP_DIR / "aiagent_ui_error.log"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write("\n\n===== send task failure =====\n")
                fh.write(detail)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 样式与辅助
    # ------------------------------------------------------------------
    def _scroll_to_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _install_style(self) -> None:
        self.setFont(QFont("Inter", 10))
        self.setStyleSheet(
            """
            QMainWindow { background: #fffaf0; }
            #sidebar {
                background: #faf5e8;
                border-right: 1px solid #e5e5e5;
            }
            #canvas { background: #fffaf0; }
            #brandTitle {
                color: #0a0a0a;
                font-size: 24px;
                font-weight: 600;
                line-height: 1.1;
            }
            #brandHeader {
                background: transparent;
            }
            #brandLogo {
                background: #b8a4ed;
                color: #0a0a0a;
                border-radius: 12px;
                font-size: 16px;
                font-weight: 800;
            }
            #sectionLabel {
                color: #6a6a6a;
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 1px;
                text-transform: uppercase;
            }
            #loginTitle, #emptyTitle {
                color: #0a0a0a;
                font-size: 24px;
                font-weight: 700;
            }
            #mutedText, #statusText {
                color: #3a3a3a;
                font-size: 14px;
            }
            #errorText {
                color: #ef4444;
                font-size: 13px;
                font-weight: 600;
            }
            QComboBox, QLineEdit, QTextEdit {
                background: #fffaf0;
                color: #0a0a0a;
                border: 1px solid #e5e5e5;
                border-radius: 12px;
                padding: 10px 12px;
                selection-background-color: #b8a4ed;
            }
            QComboBox:focus, QLineEdit:focus, QTextEdit:focus {
                border: 1px solid #0a0a0a;
            }
            #primaryButton, QPushButton#primaryButton {
                background: #0a0a0a;
                color: white;
                border: 0;
                border-radius: 12px;
                padding: 12px 18px;
                font-weight: 700;
                min-height: 20px;
            }
            #secondaryButton {
                background: #fffaf0;
                color: #0a0a0a;
                border: 1px solid #e5e5e5;
                border-radius: 12px;
                padding: 10px 14px;
                font-weight: 600;
            }
            #applyPatchButton {
                background: #fffaf0;
                color: #0a0a0a;
                border: 0;
                border-radius: 12px;
                padding: 10px 14px;
                font-weight: 700;
            }
            QPushButton:disabled {
                background: #e5e5e5;
                color: #6a6a6a;
            }
            #sessionList {
                background: transparent;
                border: 0;
                color: #0a0a0a;
            }
            #fileTree {
                background: #fffaf0;
                color: #0a0a0a;
                border: 1px solid #e5e5e5;
                border-radius: 14px;
                padding: 6px;
                font-size: 13px;
            }
            #fileTree::item {
                min-height: 24px;
                padding: 2px 4px;
            }
            #fileTree::item:selected {
                background: #b8a4ed;
                color: #0a0a0a;
                border-radius: 6px;
            }
            #sessionList::item {
                background: #f5f0e0;
                border-radius: 14px;
                padding: 12px;
                margin: 5px 0;
            }
            #sessionList::item:selected {
                background: #b8a4ed;
                color: #0a0a0a;
            }
            #userCard, #topBar, #composer, #emptyState {
                background: #f5f0e0;
                border: 1px solid #e5e5e5;
                border-radius: 18px;
            }
            #statusPill {
                background: #a4d4c5;
                color: #0a0a0a;
                border-radius: 999px;
                padding: 6px 12px;
                font-weight: 700;
            }
            #chatScroll {
                background: transparent;
                border: 0;
            }
            #userBubble {
                background: #ffb084;
                color: #0a0a0a;
                border-radius: 18px;
                border: 0;
            }
            #assistantBubble {
                background: #f5f0e0;
                color: #0a0a0a;
                border-radius: 18px;
                border: 1px solid #e5e5e5;
            }
            #bubbleHeader {
                font-weight: 800;
                color: #0a0a0a;
            }
            #bubbleBody {
                background: transparent;
                border: 0;
                color: #0a0a0a;
                font-family: Consolas, "JetBrains Mono", monospace;
                font-size: 14px;
            }
            #patchBar {
                background: #1a3a3a;
                border: 0;
                border-radius: 14px;
            }
            #patchLabel {
                color: #ffffff;
                font-weight: 700;
            }
            """
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
