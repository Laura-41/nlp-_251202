# -*- coding: utf-8 -*-
"""
文本预处理模块：统一编码、空白、标点等
"""

import re
import unicodedata
from typing import List


def normalize_text(text: str, 
                  normalize_whitespace: bool = True,
                  normalize_punctuation: bool = True,
                  normalize_quotes: bool = True,
                  remove_extra_blank_lines: bool = False) -> str:
    """
    统一文本格式
    
    Args:
        text: 原始文本
        normalize_whitespace: 是否统一空白符
        normalize_punctuation: 是否统一标点
        normalize_quotes: 是否统一引号
        remove_extra_blank_lines: 是否移除多余空行
    
    Returns:
        规范化后的文本
    """
    if not text:
        return ""
    
    # 统一空白符
    if normalize_whitespace:
        # 将全角空白转为半角
        text = text.replace('\u3000', ' ')  # 全角空格
        # 将多个连续空白符合并为一个空格
        text = re.sub(r'[ \t]+', ' ', text)
        # 行首行尾空白
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)
    
    # 统一标点符号（统一为全角中文标点）
    if normalize_punctuation:
        # 半角标点转全角
        punctuation_map = {
            ',': '，', '.': '。', ';': '；', ':': '：',
            '?': '？', '!': '！', '(': '（', ')': '）',
            '[': '【', ']': '】', '<': '《', '>': '》',
        }
        for half, full in punctuation_map.items():
            text = text.replace(half, full)
    
    # 统一引号
    if normalize_quotes:
        # 将各种引号统一为中文引号
        # 注意：这里保留中文引号，因为中文文本常用
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace("'", ''').replace("'", ''')
        # 也可以统一为半角引号，根据需求调整
        # text = text.replace('"', '"').replace('"', '"')
        # text = text.replace(''', "'").replace(''', "'")
    
    # 移除多余空行
    if remove_extra_blank_lines:
        text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text


def split_by_chapter(text: str, pattern: str = None) -> List[tuple]:
    """
    按章节分割文本
    
    Args:
        text: 文本内容
        pattern: 章节标题正则表达式
    
    Returns:
        [(章节标题, 章节内容), ...] 列表
    """
    if pattern is None:
        # 默认章节模式：第X回
        pattern = r'第[一二三四五六七八九十百]+回\s+[^\n]+'
    
    chapters = []
    matches = list(re.finditer(pattern, text))
    
    if not matches:
        # 如果没有找到章节，将整个文本作为一章
        return [("全文", text)]
    
    # 【关键修复】保留第一个章节之前的内容（书名、简介等）
    first_chapter_start = matches[0].start()
    if first_chapter_start > 0:
        prologue = text[:first_chapter_start]
        if prologue.strip():  # 检查是否为空，但不修改内容
            chapters.append(("前言", prologue))
    
    for i, match in enumerate(matches):
        start = match.start()
        title = match.group().strip()
        
        # 确定章节结束位置
        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)
        
        # 【关键】完全保留原文，不做任何修改
        # 包括标题后的换行符、章节末尾的换行符等
        content = text[start:end]
        chapters.append((title, content))
    
    return chapters


def split_into_sentences(text: str) -> List[str]:
    """
    将文本分割成句子（完全保留原文格式）
    
    Args:
        text: 文本内容
    
    Returns:
        句子列表
    """
    if not text:
        return []
    
    # 按句号、问号、感叹号、换行符分割
    # 保留分隔符
    sentences = re.split(r'([。！？\n]+)', text)
    
    result = []
    for i in range(0, len(sentences), 2):
        if i < len(sentences):
            sentence = sentences[i]
            if i + 1 < len(sentences):
                sentence += sentences[i + 1]
            # 【关键】不使用strip()，完全保留原文
            # 只有当整个句子完全为空时才跳过
            if sentence:
                result.append(sentence)
    
    return result


def split_into_segments(text: str, max_length: int = 1000) -> List[str]:
    """
    将文本分割成固定长度的段落（基于句子）
    
    Args:
        text: 文本内容
        max_length: 最大段落长度
    
    Returns:
        段落列表
    """
    if len(text) <= max_length:
        return [text]
    
    # 先分割成句子
    sentences = split_into_sentences(text)
    
    if not sentences:
        return [text]
    
    segments = []
    current_segment = ""
    
    for sentence in sentences:
        # 如果当前段落加上新句子不超过最大长度，添加
        if len(current_segment) + len(sentence) + 1 <= max_length:
            if current_segment:
                current_segment += sentence
            else:
                current_segment = sentence
        else:
            # 当前段落已满，保存并开始新段落
            if current_segment:
                segments.append(current_segment.strip())
            current_segment = sentence
    
    # 添加最后一个段落
    if current_segment:
        segments.append(current_segment.strip())
    
    return segments


def clean_text(text: str) -> str:
    """
    清理文本：移除特殊字符、统一格式等
    
    Args:
        text: 原始文本
    
    Returns:
        清理后的文本
    """
    # 移除零宽字符
    text = re.sub(r'[\u200b-\u200d\ufeff]', '', text)
    
    # 统一换行符
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    return text

