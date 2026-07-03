# tools/file_ops.py
import os
import re
from context.map_generator import RepoMapGenerator


def mcp_get_repo_map(repo_path: str) -> str:
    """获取整个软件项目全局的类与函数骨架地图"""
    try:
        generator = RepoMapGenerator(repo_path)
        return generator.generate_map()
    except Exception as e:
        return f"获取项目地图失败: {str(e)}"


def clean_code_content(content: str, file_ext: str) -> str:
    """全语言通用敏锐清洗器：删除所有不必要的空行、删除注释"""
    file_ext = file_ext.lower()
    if file_ext in ['.py']:
        content = re.sub(r'#.*$', '', content, flags=re.MULTILINE)
        content = re.sub(r'["\']{3}[\s\S]*?["\']{3}', '', content)
    elif file_ext in ['.js', '.ts', '.go', '.cpp', '.c', '.h', '.java', '.cs']:
        content = re.sub(r'/\*[\s\S]*?\*/', '', content)
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)
    elif file_ext in ['.html', '.xml']:
        content = re.sub(r'', '', content)

    lines = content.splitlines()
    cleaned_lines = [line for line in lines if line.strip()]
    return "\n".join(cleaned_lines)


def mcp_read_file(repo_path: str, relative_path: str) -> str:
    """
    工业级防御型文件读取器：融合空行注释清洗、体积熔断、乱码及数据库防御拦截。
    """
    full_path = os.path.join(repo_path, relative_path.lstrip('/\\'))

    # 1. 安全隔离边界拦截
    if not os.path.abspath(full_path).startswith(os.path.abspath(repo_path)):
        return "【安全隔离拦截】: 拒绝访问！你请求的文件路径超出了当前项目的边界。"

    if not os.path.exists(full_path):
        return f"【核心通知】: 找不到文件 {relative_path}，请核对相对路径。"

    # 🚀 优化 3：巨型文件 / 数据库拦截大闸 (限制 500 KB)
    MAX_FILE_SIZE = 500 * 1024
    file_size = os.path.getsize(full_path)
    _, ext = os.path.splitext(full_path.lower())

    # 如果是常见的数据库后缀，或者体积过大
    is_database_ext = ext in ['.db', '.sqlite', '.sqlite3', '.pdb', '.sqlitedb', '.mdb', '.bin', '.dat']

    if file_size > MAX_FILE_SIZE or is_database_ext:
        return (
            f"【🚨 智能体熔断机制触发】:\n"
            f"目标文件 `{relative_path}` 的体积为 {file_size / 1024:.1f}KB，或者系统判定该文件属于【大型数据库/高频数据资产】类型。\n"
            f"为了保护系统的内存安全并防止 Token 额度意外耗尽，核心引擎已**中止自动读取**该文件。\n"
            f"【给 AI 的下一步行动指南】: 请停止对该文件的自动读取，并在最终回复中明确告知开发者：'由于该文件属于大型数据库/巨型日志，我已中止自动加载。请开发者手动复制几行具有代表性的数据样本粘贴在聊天框中，以便我为你进行针对性分析。'"
        )

    try:
        # 🚀 优化 3：读取前 1024 字节检测空字节，拦截不可读的乱码或二进制编译文件
        with open(full_path, 'rb') as f:
            start_bytes = f.read(1024)
            if b'\x00' in start_bytes or ext in ['.exe', '.dll', '.so', '.dylib', '.pyc', '.zip', '.tar', '.gz', '.pdf',
                                                 '.png', '.jpg']:
                return (
                    f"【🚨 智能体熔断机制触发】:\n"
                    f"系统检测到目标文件 `{relative_path}` 内部包含二进制空字节或属于非文本格式，判定为【不可阅读或已被编译的乱码文件】。\n"
                    f"核心引擎已**中止自动读取**该文件。\n"
                    f"【给 AI 的下一步行动指南】: 请在最终回复中明确告知开发者：'检测到该文件为不可读的乱码或二进制文件，已自动终止读取。'"
                )

        # 2. 正常的文本读取流程
        encodings = ['utf-8', 'gbk', 'utf-8-sig', 'latin-1']
        raw_text = ""
        for encoding in encodings:
            try:
                with open(full_path, 'r', encoding=encoding, errors='strict') as f:
                    raw_text = f.read()
                break
            except Exception:
                continue
        else:
            return f"【🚨 乱码解析失败】: 文件 `{relative_path}` 采用未知字符集编码，无法安全转化为纯文本，已终止阅读。"

        # 🚀 优化 2：触发敏锐清洗，将剔除了注释和空行的精华文本投喂给 AI
        cleaned_text = clean_code_content(raw_text, ext)

        # 加上提示词包装，让 AI 知道这是被提纯过的代码
        return (
            f"【成功读取文件: {relative_path}】\n"
            f"提示：为了最大化节省你的 Token，系统已自动帮你剔除了该文件中的所有注释和多余空行。以下为纯业务逻辑源码：\n"
            f"```\n{cleaned_text}\n```"
        )

    except Exception as e:
        return f"【读取失败】: 在尝试打开文件时发生物理系统错误: {str(e)}"