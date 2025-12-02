# -*- coding: utf-8 -*-
"""
合成模块：将对齐和解析后的段落合并成最终文本
"""

from typing import List, Dict
from resolver import resolve_conflict, resolve_with_llm
import config


def merge_aligned_segments(aligned_segments: List[Dict],
                          use_llm: bool = False,
                          context_length: int = 200) -> tuple:
    """
    合并对齐后的段落
    
    Args:
        aligned_segments: 对齐后的段落列表
        use_llm: 是否使用LLM解析冲突
        context_length: 上下文长度
    
    Returns:
        (最终文本, 差异日志)
    """
    import sys
    import time
    
    output_text = []
    diff_log = []
    context = ""
    
    # 统计信息
    total_segments = len(aligned_segments)
    diff_count = 0
    llm_call_count = 0
    llm_total_time = 0.0
    
    # 统计差异段落数量
    for seg in aligned_segments:
        if seg.get("type") == "different":
            diff_count += 1
    
    if config.VERBOSE and diff_count > 0:
        print(f"\n  开始处理 {diff_count} 个差异段落...")
        if use_llm and config.USE_LLM:
            print(f"  使用LLM解析冲突（模型: {config.LLM_MODEL}）")
    
    for i, segment in enumerate(aligned_segments):
        seg_type = segment.get("type", "unknown")
        seg_a = segment.get("a")
        seg_b = segment.get("b")
        
        if seg_type == "identical":
            # 完全相同，直接使用（保持原样）
            resolved = seg_a
            output_text.append(resolved)
            context = update_context(context, resolved, context_length)
        
        elif seg_type == "different":
            # 有差异，需要解析
            if use_llm and config.USE_LLM:
                # 使用配置的模型和提供商
                model = config.LLM_MODEL
                
                # 显示进度
                current_diff = sum(1 for j in range(i) if aligned_segments[j].get("type") == "different") + 1
                progress_pct = int(current_diff * 100 / diff_count) if diff_count > 0 else 0
                if config.VERBOSE:
                    print(f"\n  [{progress_pct:3d}%] LLM调用 {current_diff}/{diff_count} - 段落 {i+1}/{total_segments}", end="", flush=True)
                
                start_time = time.time()
                llm_analysis = None
                try:
                    resolved, llm_analysis = resolve_with_llm(
                        seg_a, seg_b, context, model, return_analysis=True
                    )
                    elapsed_time = time.time() - start_time
                    llm_call_count += 1
                    llm_total_time += elapsed_time
                    
                    if config.VERBOSE:
                        print(f" ✓ ({elapsed_time:.2f}秒)")
                except Exception as e:
                    elapsed_time = time.time() - start_time
                    if config.VERBOSE:
                        print(f" ✗ 失败，使用规则方法 ({elapsed_time:.2f}秒)")
                        print(f"    错误: {str(e)[:100]}")
                    resolved = resolve_conflict(
                        seg_a, seg_b, context,
                        config.USE_FREQUENCY_ANALYSIS,
                        config.USE_PUNCTUATION_RULES
                    )
                    llm_analysis = {
                        "selected_version": None,
                        "reason": f"LLM调用失败: {str(e)[:100]}",
                        "text": resolved
                    }
            else:
                resolved = resolve_conflict(
                    seg_a, seg_b, context,
                    config.USE_FREQUENCY_ANALYSIS,
                    config.USE_PUNCTUATION_RULES
                    )
            
            # ⚠️ 不做任何规范化！直接使用LLM或规则方法选择的版本
            # LLM已经判断了哪个版本更正确（包括标点、空白、引号等）
            output_text.append(resolved)
            context = update_context(context, resolved, context_length)
            
            # 记录差异
            diff_entry = {
                "index": i,
                "type": "different",
                "original_a": seg_a[:100] + "..." if len(seg_a) > 100 else seg_a,
                "original_b": seg_b[:100] + "..." if len(seg_b) > 100 else seg_b,
                "resolved": resolved[:100] + "..." if len(resolved) > 100 else resolved,
                "similarity": segment.get("similarity", 0.0)
            }
            
            # 如果使用了LLM，添加分析信息
            if use_llm and config.USE_LLM and llm_analysis:
                diff_entry["llm_analysis"] = {
                    "selected_version": llm_analysis.get("selected_version"),
                    "reason": llm_analysis.get("reason", ""),
                    "method": "LLM"
                }
            else:
                # 使用规则方法，尝试判断选择了哪个版本
                from align import calculate_similarity
                sim_a = calculate_similarity(resolved, seg_a)
                sim_b = calculate_similarity(resolved, seg_b)
                selected_version = "A" if sim_a > sim_b else "B"
                diff_entry["llm_analysis"] = {
                    "selected_version": selected_version,
                    "reason": "使用规则方法（标点、空白、引号检查等）",
                    "method": "规则"
                }
            
            diff_log.append(diff_entry)
        
        elif seg_type == "only_a":
            # 只在A中存在（保持原样）
            resolved = seg_a
            output_text.append(resolved)
            context = update_context(context, resolved, context_length)
            diff_log.append({
                "index": i,
                "type": "only_a",
                "text": resolved[:100] + "..." if len(resolved) > 100 else resolved
            })
        
        elif seg_type == "only_b":
            # 只在B中存在（保持原样）
            resolved = seg_b
            output_text.append(resolved)
            context = update_context(context, resolved, context_length)
            diff_log.append({
                "index": i,
                "type": "only_b",
                "text": resolved[:100] + "..." if len(resolved) > 100 else resolved
            })
    
    # 显示统计信息
    if config.VERBOSE and use_llm and config.USE_LLM and llm_call_count > 0:
        avg_time = llm_total_time / llm_call_count if llm_call_count > 0 else 0
        print(f"\n  LLM调用统计:")
        print(f"    成功调用: {llm_call_count}/{diff_count}")
        print(f"    总耗时: {llm_total_time:.2f}秒")
        print(f"    平均耗时: {avg_time:.2f}秒/次")
    
    # 直接拼接所有片段，片段内保留原始的换行和空白
    final_text = "".join(output_text)
    
    # 【关键修复】全局修复英文引号为中文引号
    # 统计最终文本中的引号类型
    chinese_left_quote = '\u201c'  # "
    chinese_right_quote = '\u201d'  # "
    english_quote = chr(34)  # " (ASCII 34)
    
    chinese_double_count = final_text.count(chinese_left_quote) + final_text.count(chinese_right_quote)
    english_double_count = final_text.count(english_quote)
    
    # 如果存在英文引号，且中文引号数量远大于英文引号，则全部替换
    if english_double_count > 0 and chinese_double_count > english_double_count * 10:
        if config.VERBOSE:
            print(f"\n  检测到 {english_double_count} 个英文双引号，正在转换为中文引号...")
        
        # 智能替换：成对的 " 替换为 " 和 "
        result = []
        in_quote = False
        for char in final_text:
            if char == english_quote:
                if not in_quote:
                    result.append(chinese_left_quote)  # 左引号
                    in_quote = True
                else:
                    result.append(chinese_right_quote)  # 右引号
                    in_quote = False
            else:
                result.append(char)
        final_text = ''.join(result)
        
        if config.VERBOSE:
            print(f"  ✓ 已将所有英文引号转换为中文引号")
    
    return final_text, diff_log


def update_context(context: str, new_text: str, max_length: int) -> str:
    """
    更新上下文，保持最大长度
    
    Args:
        context: 当前上下文
        new_text: 新文本
        max_length: 最大长度
    
    Returns:
        更新后的上下文
    """
    context = context + new_text
    if len(context) > max_length:
        context = context[-max_length:]
    return context


def validate_output(text: str) -> Dict:
    """
    验证输出文本的质量
    
    Args:
        text: 输出文本
    
    Returns:
        验证结果字典
    """
    issues = []
    
    # 检查括号配对
    left_brackets = text.count('(') + text.count('（') + text.count('[') + text.count('【')
    right_brackets = text.count(')') + text.count('）') + text.count(']') + text.count('】')
    if left_brackets != right_brackets:
        issues.append(f"括号不配对: 左括号{left_brackets}个, 右括号{right_brackets}个")
    
    # 检查引号配对（使用Unicode字符明确指定）
    left_double_1 = text.count('\u201c')  # "
    left_double_2 = text.count('"')  # "
    left_single = text.count('\u2018')  # '
    left_quotes = left_double_1 + left_double_2 + left_single
    
    right_double_1 = text.count('\u201d')  # "
    right_double_2 = text.count('"')  # "
    right_single = text.count('\u2019')  # '
    right_quotes = right_double_1 + right_double_2 + right_single
    
    if left_quotes != right_quotes:
        issues.append(f"引号不配对: 左引号{left_quotes}个, 右引号{right_quotes}个")
    
    # 检查是否有异常长的空白
    if '\n\n\n' in text:
        issues.append("存在多个连续空行")
    
    # 检查是否有异常字符
    import re
    if re.search(r'[^\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\w\s\.,;:!?()[\]{}"\']', text):
        issues.append("存在异常字符")
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "text_length": len(text),
        "char_count": len([c for c in text if '\u4e00' <= c <= '\u9fff'])
    }

