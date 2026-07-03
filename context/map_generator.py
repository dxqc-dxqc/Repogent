"""项目拓扑地图生成器。"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import List


class RepoMapGenerator:
    """使用 os.walk + ast 生成 Markdown 格式静态代码雷达地图。"""

    IGNORE_DIRS = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "venv",
        ".venv",
        "node_modules",
        "target",
        "dist",
        "build",
        ".idea",
        ".vscode",
    }
    TEXT_EXTS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".json", ".yaml", ".yml", ".toml", ".md"}

    def __init__(self, repo_path: str, ignore_dirs=None):
        self.repo_path = Path(repo_path or ".").resolve()
        self.ignore_dirs = set(ignore_dirs or self.IGNORE_DIRS)

    def generate_map(self) -> str:
        """遍历项目并生成 Markdown 地图，供 builder 固定注入 System Prompt 顶部。"""
        lines = ["# 🧭 项目全局静态代码拓扑地图", f"- **项目根目录**: `{self.repo_path}`", ""]
        if not self.repo_path.exists():
            return "\n".join(lines + ["- 项目目录不存在，无法生成地图。"])

        for root, dirs, files in os.walk(self.repo_path):
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs]
            for name in sorted(files):
                path = Path(root) / name
                if path.suffix.lower() not in self.TEXT_EXTS:
                    continue
                rel = path.relative_to(self.repo_path).as_posix()
                if path.suffix.lower() == ".py":
                    lines.extend(self._python_map(path, rel))
                else:
                    lines.append(f"## 📄 `{rel}`")
                    lines.append("- 非 Python 文本资产：已纳入路径雷达，必要时可由 MCP 工具读取全文。")
                    lines.append("")
        return "\n".join(lines) if len(lines) > 3 else "# 🧭 项目全局静态代码拓扑地图\n- 未发现可索引源码文件。"

    def _python_map(self, path: Path, rel: str) -> List[str]:
        lines = [f"## 🐍 `{rel}`"]
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source)
        except Exception as exc:
            return [f"## 🐍 `{rel}`", f"- 解析失败: {exc}", ""]

        found = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                found = True
                bases = ", ".join(ast.unparse(b) for b in node.bases) if node.bases else ""
                suffix = f"({bases})" if bases else ""
                lines.append(f"- **class** `{node.name}{suffix}` · line {node.lineno}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        lines.append(f"  - **{prefix}** `{item.name}{self._signature(item)}` · line {item.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found = True
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                lines.append(f"- **{prefix}** `{node.name}{self._signature(node)}` · line {node.lineno}")

        if not found:
            lines.append("- 未发现顶层 class/def。")
        lines.append("")
        return lines

    @staticmethod
    def _signature(node: ast.AST) -> str:
        args = getattr(node, "args", None)
        if not args:
            return "()"
        parts = [a.arg for a in args.args]
        if args.vararg:
            parts.append("*" + args.vararg.arg)
        parts.extend(a.arg for a in args.kwonlyargs)
        if args.kwarg:
            parts.append("**" + args.kwarg.arg)
        return "(" + ", ".join(parts) + ")"
