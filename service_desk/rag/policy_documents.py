import hashlib
import json
import os
from typing import List, Dict, Any

from service_desk.paths import POLICY_DOCS_DIR

def load_policy_chunks(docs_dir: str) -> List[Dict[str, Any]]:
    """
    读取指定目录下的 .md 政策文件，按“一条款一块”的规则切分。
    """
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(f"政策目录不存在: {docs_dir}")

    # 按文件名排序，只读取 .md 文件
    files = sorted([f for f in os.listdir(docs_dir) if f.endswith('.md')])

    if not files:
        raise ValueError(f"目录 {docs_dir} 中没有找到任何 .md 文件")

    chunks = []

    for filename in files:
        filepath = os.path.join(docs_dir, filename)

        # 使用 utf-8-sig 读取，自动处理 Windows 下可能存在的 BOM 头
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()

        document_title = ""
        file_chunk_start = len(chunks)
        current_section = None
        current_body_lines = []
        seen_sections = set() # 用于检查当前文件内是否有重复条款

        # 内部辅助函数：用于保存当前收集到的条款块
        def save_current_chunk():
            if current_section is None:
                return

            # 拼接正文，并去除首尾多余的空白字符（但保留段落中间的换行）
            body_text = "".join(current_body_lines).strip()

            # 条款没有正文，明确报错
            if not body_text:
                raise ValueError(f"文件 {filename} 的条款 '{current_section}' 没有正文内容")

            # 同一文件出现重复条款标题，明确报错
            if current_section in seen_sections:
                raise ValueError(f"文件 {filename} 中出现重复的条款标题: '{current_section}'")

            seen_sections.add(current_section)

            # 组装完整的文本内容（包含条款标题和正文）
            text = f"{current_section}\n{body_text}"

            # chunk_id 使用“文件名＋条款标题”
            chunk_id = f"{filename}::{current_section}"

            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": {
                    "source": filename,
                    "document_title": document_title,
                    "section": current_section
                }
            })

        for line in lines:
            # 以 # 开头的是文档标题（注意排除 ## ）
            if line.startswith("# ") and not line.startswith("## "):
                if document_title or current_section is not None:
                    raise ValueError(f"文件 {filename} 中出现重复或位置不正确的文档标题")
                document_title = line[2:].strip()
                if not document_title:
                    raise ValueError(f"文件 {filename} 的文档标题为空")

            # 每遇到 ## ，开始一条新条款
            elif line.startswith("## "):
                if not document_title:
                    raise ValueError(f"文件 {filename} 缺少文档标题，应先提供 '# 文档标题'")
                # 遇到新条款，先把上一个条款存起来
                save_current_chunk()

                # 条款标题去除首尾空白
                current_section = line[3:].strip()
                current_body_lines = [] # 重置正文缓冲区

            else:
                # 收集正文直到下一条款或文件结束
                if current_section is not None:
                    current_body_lines.append(line)

        # 保存最后一个条款
        save_current_chunk()
        if not document_title:
            raise ValueError(f"文件 {filename} 缺少文档标题")
        if len(chunks) == file_chunk_start:
            raise ValueError(f"文件 {filename} 没有任何 '## ' 条款")

    return chunks

def corpus_digest(chunks: list[dict]) -> str:
    """指纹只包含分块正文与元数据，不受 Windows 换行、Chroma 读回顺序影响。"""
    content = sorted((row["chunk_id"], row["text"], row["metadata"]) for row in chunks)
    raw = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


if __name__ == "__main__":

    try:
        result = load_policy_chunks(str(POLICY_DOCS_DIR))
        print(f" 成功加载并切分了 {len(result)} 个政策条款块。\n")

        # 打印全部切块，方便检查条款内容与来源。
        for chunk in result:
            print(f"ID: {chunk['chunk_id']}")
            print(f"来源: {chunk['metadata']['source']}")
            print(f"文档标题: {chunk['metadata']['document_title']}")
            print(f"条款标题: {chunk['metadata']['section']}")
            print(f"完整文本:\n{chunk['text']}")
            print("-" * 40)

    except Exception as e:
        print(f" 报错了: {e}")
        sys.exit(1)
