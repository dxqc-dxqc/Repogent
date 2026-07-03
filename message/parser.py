"""代码补丁解析器。

主模型输出自动修改方案时必须包含：

[TARGET_FILE: relative/path.py]
```python
完整文件内容
```
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class ParsedPatch:
    target_file: str
    patch_content: str


class CodePatchParser:
    """解析 [TARGET_FILE: ...] 标签并进行安全原子覆盖。"""

    # 捕获目标文件：只吃到 ] 或换行，避免把后续代码块误吞进路径。
    TARGET_PATTERN = re.compile(r"\[TARGET_FILE\s*:\s*([^\]\r\n]+)\]", re.IGNORECASE)
    # 捕获 Markdown fenced code block，自动剥离 ```python / ```ts 等围栏。
    FENCED_BLOCK_PATTERN = re.compile(r"```(?:[a-zA-Z0-9_+.-]+)?\s*\n([\s\S]*?)```", re.MULTILINE)

    @classmethod
    def parse(cls, ai_response: str) -> List[ParsedPatch]:
        """解析一个回复里的一个或多个目标文件补丁。"""
        text = str(ai_response or "")
        matches = list(cls.TARGET_PATTERN.finditer(text))
        patches: List[ParsedPatch] = []
        for idx, match in enumerate(matches):
            target = match.group(1).strip().strip("`'\"")
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            patch_content = cls._strip_fence(body)
            if target and patch_content:
                patches.append(ParsedPatch(target_file=target, patch_content=patch_content))
        return patches

    @classmethod
    def _strip_fence(cls, text: str) -> str:
        blocks = cls.FENCED_BLOCK_PATTERN.findall(text)
        if blocks:
            return "\n\n".join(block.rstrip("\n") for block in blocks).strip() + "\n"
        return text.strip() + ("\n" if text.strip() else "")

    @staticmethod
    def resolve_target(repo_path: str, target_file: str) -> Path:
        """将相对路径解析到项目根内，防止 ../ 越界覆盖。"""
        root = Path(repo_path).resolve()
        target = (root / target_file).resolve()
        if root != target and root not in target.parents:
            raise ValueError(f"安全拦截：目标文件越过项目根目录: {target_file}")
        return target

    @classmethod
    def apply_patch(cls, file_path: str, patch_content: str) -> bool:
        """安全、原子化覆盖文件。

        写入流程：同目录临时文件 -> flush/fsync -> os.replace。
        这样前端点击确定时即使中途异常，也不会留下半截文件。
        """
        target = Path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as tmp:
                tmp.write(patch_content)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, target)
            return True
        except Exception:
            try:
                os.unlink(tmp_name)
            except Exception:
                pass
            raise

    @classmethod
    def apply_response(cls, repo_path: str, ai_response: str) -> Tuple[bool, str]:
        patches = cls.parse(ai_response)
        if not patches:
            return False, "未检测到 [TARGET_FILE: 相对路径] 标签，无法自动应用。"
        applied = []
        for patch in patches:
            target = cls.resolve_target(repo_path, patch.target_file)
            cls.apply_patch(str(target), patch.patch_content)
            applied.append(patch.target_file)
        return True, "已原子化应用补丁: " + ", ".join(applied)


class DiffParser:
    """兼容旧 UI 的包装类。新逻辑以 CodePatchParser 为准。"""

    @staticmethod
    def parse_blocks(ai_response: str):
        return [{"target_file": p.target_file, "replace": p.patch_content, "search": ""} for p in CodePatchParser.parse(ai_response)]

    @staticmethod
    def apply_blocks(file_path: str, blocks: list) -> tuple[bool, str]:
        if not blocks:
            return False, "没有可应用的代码块。"
        try:
            CodePatchParser.apply_patch(file_path, blocks[0].get("replace", ""))
            return True, f"已原子化覆盖文件: {file_path}"
        except Exception as exc:
            return False, f"应用失败: {exc}"
