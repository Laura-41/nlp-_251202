# -*- coding: utf-8 -*-
"""
冲突解析模块：对差异段落进行决策，选择更正确的版本
"""

import re
from typing import Optional, Dict
from align import calculate_similarity


def resolve_conflict(segment_a: str, segment_b: str, 
                    context: str = "",
                    use_frequency: bool = True,
                    use_punctuation_rules: bool = True) -> str:
    """
    解析冲突：从两个差异段落中选择更正确的版本
    
    Args:
        segment_a: 文本A的段落
        segment_b: 文本B的段落
        context: 上下文（前文）
        use_frequency: 是否使用词频分析
        use_punctuation_rules: 是否使用标点规则
    
    Returns:
        解析后的文本
    """
    if not segment_a:
        return segment_b
    if not segment_b:
        return segment_a
    
    # 如果完全相同，直接返回
    if segment_a == segment_b:
        return segment_a
    
    # 1. 标点规则：优先选择标点更规范的版本
    if use_punctuation_rules:
        score_a = check_punctuation_quality(segment_a)
        score_b = check_punctuation_quality(segment_b)
        
        if abs(score_a - score_b) > 0.1:  # 差异明显
            return segment_a if score_a > score_b else segment_b
    
    # 2. 空白规则：优先选择空白更规范的版本
    whitespace_score_a = check_whitespace_quality(segment_a)
    whitespace_score_b = check_whitespace_quality(segment_b)
    
    if abs(whitespace_score_a - whitespace_score_b) > 0.1:
        return segment_a if whitespace_score_a > whitespace_score_b else segment_b
    
    # 3. 引号配对检查
    quote_score_a = check_quotes_quality(segment_a)
    quote_score_b = check_quotes_quality(segment_b)
    
    if quote_score_a != quote_score_b:
        return segment_a if quote_score_a > quote_score_b else segment_b
    
    # 4. 词频分析（如果启用）
    if use_frequency and context:
        freq_score_a = calculate_context_similarity(segment_a, context)
        freq_score_b = calculate_context_similarity(segment_b, context)
        
        if abs(freq_score_a - freq_score_b) > 0.05:
            return segment_a if freq_score_a > freq_score_b else segment_b
    
    # 5. 默认策略：选择更长的版本（通常包含更多信息）
    # 或者选择与上下文更相似的版本
    if len(segment_a) != len(segment_b):
        # 如果长度差异较大，选择更长的
        if abs(len(segment_a) - len(segment_b)) > len(segment_a) * 0.2:
            return segment_a if len(segment_a) > len(segment_b) else segment_b
    
    # 6. 最后：选择与上下文更相似的版本
    if context:
        sim_a = calculate_similarity(segment_a, context[-200:])
        sim_b = calculate_similarity(segment_b, context[-200:])
        return segment_a if sim_a > sim_b else segment_b
    
    # 默认返回A
    return segment_a


def check_punctuation_quality(text: str) -> float:
    """
    检查标点符号质量
    
    Returns:
        质量分数 [0, 1]，越高越好
    """
    if not text:
        return 0.0
    
    score = 1.0
    
    # 检查句号、问号、感叹号后是否有空格（中文通常不需要）
    # 但这里我们主要检查是否有不规范的标点
    
    # 检查是否有连续的标点
    if re.search(r'[。！？]{2,}', text):
        score -= 0.2
    
    # 检查是否有不匹配的括号
    left_brackets = text.count('(') + text.count('（') + text.count('[') + text.count('【')
    right_brackets = text.count(')') + text.count('）') + text.count(']') + text.count('】')
    if left_brackets != right_brackets:
        score -= 0.3
    
    # 检查是否有全角半角混用（简化检查）
    has_fullwidth = bool(re.search(r'[，。；：？！]', text))
    has_halfwidth = bool(re.search(r'[,.;:?!]', text))
    if has_fullwidth and has_halfwidth:
        score -= 0.1
    
    return max(0.0, score)


def check_whitespace_quality(text: str) -> float:
    """
    检查空白符质量
    
    Returns:
        质量分数 [0, 1]
    """
    if not text:
        return 0.0
    
    score = 1.0
    
    # 检查是否有多个连续空格
    if re.search(r' {2,}', text):
        score -= 0.2
    
    # 检查是否有制表符（中文文本通常不使用）
    if '\t' in text:
        score -= 0.1
    
    # 检查行首行尾是否有不必要的空格
    lines = text.split('\n')
    for line in lines:
        if line and (line[0] == ' ' or line[-1] == ' '):
            score -= 0.05
    
    return max(0.0, score)


def check_quotes_quality(text: str) -> int:
    """
    检查引号配对质量
    
    Returns:
        配对正确的引号对数
    """
    if not text:
        return 0
    
    # 统计各种左引号（使用Unicode字符明确指定）
    left_double_1 = text.count('\u201c')  # "
    left_double_2 = text.count('"')  # "
    left_single = text.count('\u2018')  # '
    left_quotes = left_double_1 + left_double_2 + left_single
    
    # 统计各种右引号
    right_double_1 = text.count('\u201d')  # "
    right_double_2 = text.count('"')  # "
    right_single = text.count('\u2019')  # '
    right_quotes = right_double_1 + right_double_2 + right_single
    
    # 简单检查：左右引号数量是否相等
    return min(left_quotes, right_quotes)


def calculate_context_similarity(text: str, context: str) -> float:
    """
    计算文本与上下文的相似度
    
    Args:
        text: 待检查文本
        context: 上下文
    
    Returns:
        相似度分数
    """
    if not context:
        return 0.5
    
    # 提取上下文中的常见字符/词
    # 简化实现：使用字符n-gram
    from align import calculate_similarity
    
    # 取上下文的最后部分
    context_suffix = context[-100:] if len(context) > 100 else context
    
    # 计算文本开头的相似度
    text_prefix = text[:100] if len(text) > 100 else text
    
    return calculate_similarity(text_prefix, context_suffix)


def resolve_with_llm(segment_a: str, segment_b: str, 
                    context: str = "",
                    model: str = None,
                    return_analysis: bool = False) -> tuple:
    """
    使用LLM解析冲突（需要llm_helper模块）
    
    Args:
        segment_a: 文本A
        segment_b: 文本B
        context: 上下文
        model: 模型名称（如果为None，使用config中的配置）
        return_analysis: 是否返回分析信息
    
    Returns:
        如果return_analysis=True: (解析后的文本, 分析信息字典)
        如果return_analysis=False: 解析后的文本
    """
    try:
        import config
        from llm_helper import call_llm_for_resolution
        
        # 如果未指定模型，使用配置中的模型
        if model is None:
            model = config.LLM_MODEL
        
        result = call_llm_for_resolution(
            segment_a, segment_b, context, model,
            config.LLM_TEMPERATURE, config.LLM_MAX_TOKENS,
            return_analysis
        )
        
        return result
    except ImportError:
        # 如果LLM模块不可用，回退到规则方法
        if return_analysis:
            resolved = resolve_conflict(segment_a, segment_b, context)
            return resolved, {"selected_version": None, "reason": "LLM模块不可用，使用规则方法", "text": resolved}
        return resolve_conflict(segment_a, segment_b, context)
    except Exception as e:
        if return_analysis:
            resolved = resolve_conflict(segment_a, segment_b, context)
            return resolved, {"selected_version": None, "reason": f"LLM解析失败: {str(e)[:100]}", "text": resolved}
        print(f"LLM解析失败，使用规则方法: {e}")
        return resolve_conflict(segment_a, segment_b, context)

