# -*- coding: utf-8 -*-
"""
对齐模块：章节对齐和段落对齐
"""

import difflib
from typing import List, Tuple, Dict
from preprocess import split_by_chapter, split_into_segments


def calculate_similarity(text_a: str, text_b: str) -> float:
    """
    计算两个文本的相似度（使用SequenceMatcher）
    
    Args:
        text_a: 文本A
        text_b: 文本B
    
    Returns:
        相似度分数 [0, 1]
    """
    if not text_a and not text_b:
        return 1.0
    if not text_a or not text_b:
        return 0.0
    
    # 使用difflib计算相似度
    matcher = difflib.SequenceMatcher(None, text_a, text_b)
    return matcher.ratio()


def align_chapters(chapters_a: List[Tuple[str, str]], 
                  chapters_b: List[Tuple[str, str]]) -> List[Dict]:
    """
    对齐两个文本的章节
    
    Args:
        chapters_a: 文本A的章节列表 [(标题, 内容), ...]
        chapters_b: 文本B的章节列表 [(标题, 内容), ...]
    
    Returns:
        对齐后的章节对列表 [{"a": (标题, 内容), "b": (标题, 内容)}, ...]
    """
    aligned = []
    
    # 简单的基于标题的匹配
    # 如果标题相同或相似，则认为是对应章节
    i, j = 0, 0
    
    while i < len(chapters_a) and j < len(chapters_b):
        title_a, content_a = chapters_a[i]
        title_b, content_b = chapters_b[j]
        
        # 提取章节号（如"第一回"）
        chapter_num_a = extract_chapter_number(title_a)
        chapter_num_b = extract_chapter_number(title_b)
        
        if chapter_num_a == chapter_num_b:
            # 章节号相同，直接对齐
            aligned.append({
                "a": (title_a, content_a),
                "b": (title_b, content_b)
            })
            i += 1
            j += 1
        elif chapter_num_a < chapter_num_b:
            # A的章节号较小，A前进
            aligned.append({
                "a": (title_a, content_a),
                "b": None
            })
            i += 1
        else:
            # B的章节号较小，B前进
            aligned.append({
                "a": None,
                "b": (title_b, content_b)
            })
            j += 1
    
    # 处理剩余章节
    while i < len(chapters_a):
        title_a, content_a = chapters_a[i]
        aligned.append({
            "a": (title_a, content_a),
            "b": None
        })
        i += 1
    
    while j < len(chapters_b):
        title_b, content_b = chapters_b[j]
        aligned.append({
            "a": None,
            "b": (title_b, content_b)
        })
        j += 1
    
    return aligned


def extract_chapter_number(title: str) -> int:
    """
    从章节标题中提取章节号
    
    Args:
        title: 章节标题，如"第一回 张天师祈禳瘟疫"
    
    Returns:
        章节号（整数）
    """
    import re
    # 中文数字映射
    chinese_nums = {
        '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
        '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
        '百': 100
    }
    
    # 匹配"第X回"
    match = re.search(r'第([一二三四五六七八九十百]+)回', title)
    if match:
        num_str = match.group(1)
        # 简单处理：如果是"十"开头，需要特殊处理
        if num_str == '十':
            return 10
        elif len(num_str) == 1:
            return chinese_nums.get(num_str, 0)
        elif num_str.startswith('十'):
            # 十几
            if len(num_str) == 2:
                return 10 + chinese_nums.get(num_str[1], 0)
            else:
                # 几十几
                return chinese_nums.get(num_str[0], 0) * 10 + chinese_nums.get(num_str[2], 0)
        elif num_str.endswith('十'):
            # 几十
            return chinese_nums.get(num_str[0], 0) * 10
        else:
            # 更复杂的数字，简化处理
            return 0
    
    return 0


def align_segments(text_a: str, text_b: str, 
                  window_size: int = 1000,
                  similarity_threshold: float = 0.85) -> List[Dict]:
    """
    对齐两个文本的段落（改进版：使用句子级别对齐，避免窗口错位）
    
    Args:
        text_a: 文本A
        text_b: 文本B
        window_size: 滚动窗口大小（用于初始分段）
        similarity_threshold: 相似度阈值
    
    Returns:
        对齐后的段落对列表 [{"a": 文本, "b": 文本, "type": "identical|different|only_a|only_b"}, ...]
    """
    from preprocess import split_into_sentences
    
    # 先分割成句子
    sentences_a = split_into_sentences(text_a)
    sentences_b = split_into_sentences(text_b)
    
    if not sentences_a and not sentences_b:
        return []
    if not sentences_a:
        return [{"a": None, "b": text_b, "type": "only_b"}]
    if not sentences_b:
        return [{"a": text_a, "b": None, "type": "only_a"}]
    
    aligned = []
    
    # 使用改进的句子级别对齐算法
    # 逐句匹配，避免固定窗口导致的错位
    i, j = 0, 0
    
    while i < len(sentences_a) or j < len(sentences_b):
        if i >= len(sentences_a):
            # A已用完，B剩余
            remaining_b = ''.join(sentences_b[j:])
            if remaining_b.strip():
                aligned.append({
                    "a": None,
                    "b": remaining_b,
                    "type": "only_b"
                })
            break
        
        if j >= len(sentences_b):
            # B已用完，A剩余
            remaining_a = ''.join(sentences_a[i:])
            if remaining_a.strip():
                aligned.append({
                    "a": remaining_a,
                    "b": None,
                    "type": "only_a"
                })
            break
        
        # 尝试匹配当前句子
        sent_a = sentences_a[i]
        sent_b = sentences_b[j]
        
        sim = calculate_similarity(sent_a, sent_b)
        
        # 如果当前句子相似度足够高，直接匹配
        if sim >= similarity_threshold:
            aligned.append({
                "a": sent_a,
                "b": sent_b,
                "type": "identical",
                "similarity": sim
            })
            i += 1
            j += 1
        else:
            # 尝试构建动态窗口进行匹配
            # 从当前位置开始，累积多个句子直到找到匹配或达到窗口大小
            
            # 先尝试在B中向前查找匹配（最多看10个句子）
            best_match = None
            best_sim = sim
            best_offset_b = 0
            best_window_a = 1
            best_window_b = 1
            
            # 尝试不同的窗口大小组合
            for window_a in range(1, min(5, len(sentences_a) - i + 1)):
                seg_a = ''.join(sentences_a[i:i+window_a])
                
                # 在B中搜索最佳匹配位置（向前看最多10个句子）
                for offset_b in range(min(10, len(sentences_b) - j)):
                    test_j = j + offset_b
                    
                    # 尝试不同的B窗口大小
                    for window_b in range(1, min(5, len(sentences_b) - test_j + 1)):
                        seg_b = ''.join(sentences_b[test_j:test_j+window_b])
                        test_sim = calculate_similarity(seg_a, seg_b)
                        
                        if test_sim > best_sim:
                            best_sim = test_sim
                            best_match = {
                                "a": seg_a,
                                "b": seg_b,
                                "window_a": window_a,
                                "window_b": window_b,
                                "offset_b": offset_b
                            }
                            
                            # 如果找到很好的匹配，可以提前结束
                            if test_sim >= similarity_threshold:
                                break
                    
                    if best_sim >= similarity_threshold:
                        break
                
                if best_sim >= similarity_threshold:
                    break
            
            # 如果找到了较好的匹配
            if best_match and best_sim >= similarity_threshold * 0.7:
                # B中有未匹配的句子
                if best_match["offset_b"] > 0:
                    unmatched_b = ''.join(sentences_b[j:j+best_match["offset_b"]])
                    if unmatched_b.strip():
                        aligned.append({
                            "a": None,
                            "b": unmatched_b,
                            "type": "only_b"
                        })
                
                aligned.append({
                    "a": best_match["a"],
                    "b": best_match["b"],
                    "type": "identical" if best_sim >= similarity_threshold else "different",
                    "similarity": best_sim
                })
                
                i += best_match["window_a"]
                j = j + best_match["offset_b"] + best_match["window_b"]
            else:
                # 没有找到好的匹配，尝试单句匹配
                # 在B中向前查找单个句子匹配
                found_match = False
                for offset in range(1, min(5, len(sentences_b) - j)):
                    test_sim = calculate_similarity(sent_a, sentences_b[j + offset])
                    if test_sim >= similarity_threshold * 0.8:
                        # B中有未匹配的句子
                        if offset > 0:
                            unmatched_b = ''.join(sentences_b[j:j+offset])
                            if unmatched_b.strip():
                                aligned.append({
                                    "a": None,
                                    "b": unmatched_b,
                                    "type": "only_b"
                                })
                        aligned.append({
                            "a": sent_a,
                            "b": sentences_b[j + offset],
                            "type": "identical",
                            "similarity": test_sim
                        })
                        i += 1
                        j = j + offset + 1
                        found_match = True
                        break
                
                if not found_match:
                    # 在A中向前查找
                    for offset in range(1, min(5, len(sentences_a) - i)):
                        test_sim = calculate_similarity(sentences_a[i + offset], sent_b)
                        if test_sim >= similarity_threshold * 0.8:
                            # A中有未匹配的句子
                            if offset > 0:
                                unmatched_a = ''.join(sentences_a[i:i+offset])
                                if unmatched_a.strip():
                                    aligned.append({
                                        "a": unmatched_a,
                                        "b": None,
                                        "type": "only_a"
                                    })
                            aligned.append({
                                "a": sentences_a[i + offset],
                                "b": sent_b,
                                "type": "identical",
                                "similarity": test_sim
                            })
                            i = i + offset + 1
                            j += 1
                            found_match = True
                            break
                
                if not found_match:
                    # 完全没有匹配，标记为差异
                    aligned.append({
                        "a": sent_a,
                        "b": sent_b,
                        "type": "different",
                        "similarity": sim
                    })
                    i += 1
                    j += 1
    
    return aligned


def align_segments_small(text_a: str, text_b: str, 
                        similarity_threshold: float = 0.85) -> List[Dict]:
    """
    对齐小段文本（用于递归调用）
    
    Args:
        text_a: 文本A
        text_b: 文本B
        similarity_threshold: 相似度阈值
    
    Returns:
        对齐后的段落对列表
    """
    from preprocess import split_into_sentences
    
    sentences_a = split_into_sentences(text_a)
    sentences_b = split_into_sentences(text_b)
    
    if not sentences_a and not sentences_b:
        return []
    if not sentences_a:
        return [{"a": None, "b": text_b, "type": "only_b"}]
    if not sentences_b:
        return [{"a": text_a, "b": None, "type": "only_a"}]
    
    aligned = []
    i, j = 0, 0
    
    while i < len(sentences_a) and j < len(sentences_b):
        # 尝试匹配当前句子
        sent_a = sentences_a[i]
        sent_b = sentences_b[j]
        
        sim = calculate_similarity(sent_a, sent_b)
        
        if sim >= similarity_threshold:
            aligned.append({
                "a": sent_a,
                "b": sent_b,
                "type": "identical",
                "similarity": sim
            })
            i += 1
            j += 1
        else:
            # 尝试在B中向前查找匹配
            best_j = j
            best_sim = sim
            
            for k in range(j + 1, min(j + 3, len(sentences_b))):
                test_sim = calculate_similarity(sent_a, sentences_b[k])
                if test_sim > best_sim:
                    best_sim = test_sim
                    best_j = k
            
            # 尝试在A中向前查找匹配
            best_i = i
            for k in range(i + 1, min(i + 3, len(sentences_a))):
                test_sim = calculate_similarity(sentences_a[k], sent_b)
                if test_sim > best_sim:
                    best_sim = test_sim
                    best_i = k
                    best_j = j
            
            if best_sim >= similarity_threshold:
                # 找到了匹配
                if best_i > i:
                    for k in range(i, best_i):
                        aligned.append({
                            "a": sentences_a[k],
                            "b": None,
                            "type": "only_a"
                        })
                    i = best_i
                if best_j > j:
                    for k in range(j, best_j):
                        aligned.append({
                            "a": None,
                            "b": sentences_b[k],
                            "type": "only_b"
                        })
                    j = best_j
                
                aligned.append({
                    "a": sentences_a[i],
                    "b": sentences_b[j],
                    "type": "identical",
                    "similarity": best_sim
                })
                i += 1
                j += 1
            else:
                # 没有找到匹配
                aligned.append({
                    "a": sent_a,
                    "b": sent_b,
                    "type": "different",
                    "similarity": sim
                })
                i += 1
                j += 1
    
    # 处理剩余句子
    while i < len(sentences_a):
        aligned.append({
            "a": sentences_a[i],
            "b": None,
            "type": "only_a"
        })
        i += 1
    
    while j < len(sentences_b):
        aligned.append({
            "a": None,
            "b": sentences_b[j],
            "type": "only_b"
        })
        j += 1
    
    return aligned


def find_differences(text_a: str, text_b: str) -> List[Dict]:
    """
    找出两个文本的差异区间
    
    Args:
        text_a: 文本A
        text_b: 文本B
    
    Returns:
        差异区间列表 [{"start_a": 开始位置, "end_a": 结束位置, ...}, ...]
    """
    matcher = difflib.SequenceMatcher(None, text_a, text_b)
    differences = []
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != 'equal':
            differences.append({
                "tag": tag,
                "start_a": i1,
                "end_a": i2,
                "start_b": j1,
                "end_b": j2,
                "text_a": text_a[i1:i2],
                "text_b": text_b[j1:j2]
            })
    
    return differences

