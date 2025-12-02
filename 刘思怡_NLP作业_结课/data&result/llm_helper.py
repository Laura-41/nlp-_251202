# -*- coding: utf-8 -*-
"""
LLM辅助模块：调用大语言模型进行冲突解析（可选）
"""

import os
import json
from typing import Optional


def call_llm_for_resolution(segment_a: str, 
                           segment_b: str,
                           context: str = "",
                           model: str = "gpt-3.5-turbo",
                           temperature: float = 0.3,
                           max_tokens: int = 500,
                           return_analysis: bool = False) -> tuple:
    """
    调用LLM解析文本冲突
    
    Args:
        segment_a: 文本A
        segment_b: 文本B
        context: 上下文
        model: 模型名称
        temperature: 温度参数
        max_tokens: 最大token数
        return_analysis: 是否返回分析信息
    
    Returns:
        如果return_analysis=True: (解析后的文本, {"selected_version": "A/B", "reason": "...", "raw_response": "..."})
        如果return_analysis=False: 解析后的文本
    """
    import time
    import config
    
    # 检查是否有可用的API密钥
    provider = getattr(config, 'LLM_PROVIDER', 'zhipuai').lower()
    
    # 详细日志
    if config.VERBOSE:
        print(f"\n      [LLM] 提供商: {provider}, 模型: {model}")
        print(f"      [LLM] 文本A长度: {len(segment_a)} 字符")
        print(f"      [LLM] 文本B长度: {len(segment_b)} 字符")
        print(f"      [LLM] 正在调用API...", end="", flush=True)
    
    # 根据提供商获取API密钥
    if provider == "zhipuai":
        api_key = config.ZHIPUAI_API_KEY or os.getenv("ZHIPUAI_API_KEY")
        if not api_key:
            raise ValueError("未找到智谱AI API密钥，请在config.py中设置ZHIPUAI_API_KEY或在环境变量中设置ZHIPUAI_API_KEY")
    elif provider == "openai":
        api_key = config.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("未找到OpenAI API密钥，请在环境变量中设置OPENAI_API_KEY")
    elif provider == "dashscope":
        api_key = config.DASHSCOPE_API_KEY or os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("未找到DashScope API密钥，请在环境变量中设置DASHSCOPE_API_KEY")
    else:
        raise ValueError(f"不支持的LLM提供商: {provider}")
    
    # 构建提示词
    prompt = build_resolution_prompt(segment_a, segment_b, context, return_analysis)
    
    start_time = time.time()
    try:
        # 根据提供商选择API
        if provider == "zhipuai" or "glm" in model.lower():
            result = call_zhipuai_api(prompt, model, temperature, max_tokens, api_key)
        elif provider == "openai" or "gpt" in model.lower():
            result = call_openai_api(prompt, model, temperature, max_tokens, api_key)
        elif provider == "dashscope" or "qwen" in model.lower():
            result = call_dashscope_api(prompt, model, temperature, max_tokens, api_key)
        else:
            raise ValueError(f"不支持的模型: {model}")
        
        elapsed = time.time() - start_time
        
        if return_analysis:
            # 尝试解析JSON格式的响应
            analysis_info = parse_llm_analysis(result, segment_a, segment_b)
            
            # 确保提取出有效的文本内容
            cleaned_result = analysis_info.get("text", "")
            
            # 强制清理：如果结果包含JSON格式，必须清理
            max_clean_iterations = 3  # 最多清理3次，防止无限递归
            for _ in range(max_clean_iterations):
                if not cleaned_result or len(cleaned_result) < 10:
                    # 如果text字段无效，从原始响应中提取
                    cleaned_result = clean_llm_response(result, segment_a, segment_b)
                    break
                
                # 检查是否包含JSON格式
                if cleaned_result.startswith("{") or cleaned_result.startswith("```") or ("selected_version" in cleaned_result and "reason" in cleaned_result):
                    # 尝试清理
                    new_result = clean_llm_response(cleaned_result, segment_a, segment_b)
                    # 如果清理后还是JSON格式，且与清理前相同，说明清理失败，使用原始文本
                    if new_result == cleaned_result or (new_result.startswith("{") and len(new_result) > 100):
                        # 清理失败，尝试从原始响应中提取
                        cleaned_result = clean_llm_response(result, segment_a, segment_b)
                        break
                    cleaned_result = new_result
                else:
                    # 不包含JSON格式，清理完成
                    break
            
            # 最后检查：如果还是JSON格式，使用相似度匹配选择原始文本
            if cleaned_result.startswith("{") or ("selected_version" in cleaned_result and "reason" in cleaned_result):
                from align import calculate_similarity
                sim_a = calculate_similarity(cleaned_result, segment_a)
                sim_b = calculate_similarity(cleaned_result, segment_b)
                # 如果与原始文本都不相似，使用更相似的版本
                if sim_a < 0.3 and sim_b < 0.3:
                    cleaned_result = segment_a if sim_a > sim_b else segment_b
                else:
                    cleaned_result = segment_a if sim_a > sim_b else segment_b
            
            if config.VERBOSE:
                print(f" 完成 ({elapsed:.2f}秒)")
                print(f"      [LLM] 选择版本: {analysis_info.get('selected_version', '未知')}")
                print(f"      [LLM] 原因: {analysis_info.get('reason', '无')[:50]}...")
                print(f"      [LLM] 提取文本长度: {len(cleaned_result)} 字符")
            
            return cleaned_result, analysis_info
        else:
            # 清理LLM返回结果，提取出实际的文本内容
            cleaned_result = clean_llm_response(result, segment_a, segment_b)
            
            if config.VERBOSE:
                print(f" 完成 ({elapsed:.2f}秒)")
                print(f"      [LLM] 原始返回长度: {len(result)} 字符")
                print(f"      [LLM] 清理后长度: {len(cleaned_result)} 字符")
            
            return cleaned_result
    except Exception as e:
        elapsed = time.time() - start_time
        if config.VERBOSE:
            print(f" 失败 ({elapsed:.2f}秒)")
            print(f"      [LLM] 错误: {str(e)[:200]}")
        raise


def build_resolution_prompt(segment_a: str, segment_b: str, context: str = "", return_analysis: bool = False) -> str:
    """
    构建LLM提示词
    
    Args:
        segment_a: 文本A
        segment_b: 文本B
        context: 上下文
        return_analysis: 是否返回分析信息
    
    Returns:
        提示词文本
    """
    if return_analysis:
        # 返回JSON格式，包含选择的版本、原因和文本
        prompt = f"""你是一个中文文本校对专家。请比较以下两个版本的文本段落，选择更正确、更规范的版本。

上下文：
{context[-200:] if context else "无"}

版本A：
{segment_a}

版本B：
{segment_b}

请分析两个版本的差异，考虑以下因素：
1. 标点符号的正确性（中文文本必须使用中文标点符号）
2. 引号的配对（必须使用中文引号""''，不能使用英文引号""''）
3. 文字的准确性
4. 与上下文的一致性
5. 文本的流畅性

请以JSON格式返回结果：
{{
  "selected_version": "A" 或 "B",
  "reason": "选择此版本的详细原因（必须说明为何这个版本更正确）",
  "text": "选中版本的完整原文"
}}

⚠️ **极其重要的要求**：
1. **你的任务只是选择A或B，不是修改文本**
2. "text"字段必须是你选中版本的**逐字复制**，一个字符都不能改动
3. **绝对不能删除、添加或修改任何字符**，包括：
   - 换行符（\\n）- 原文有几个就必须有几个
   - 空格、制表符等空白符
   - 标点符号（即使你认为不对，也必须原样复制）
   - 引号（原文是什么引号就用什么引号）
4. **特别注意段落开头和结尾的换行符** - 这些是用来分隔文本块的，删除会导致文本连在一起
5. 如果原文是"第一回...\\n诗曰：\\n"，你必须返回"第一回...\\n诗曰：\\n"，一个\\n都不能少
6. 只返回JSON，不要有任何额外内容

请返回JSON："""
    else:
        # 只返回文本
        prompt = f"""你是一个中文文本校对专家。请比较以下两个版本的文本段落，选择更正确、更规范的版本。

上下文：
{context[-200:] if context else "无"}

版本A：
{segment_a}

版本B：
{segment_b}

请分析两个版本的差异，考虑以下因素：
1. 标点符号的正确性
2. 引号的配对
3. 文字的准确性
4. 与上下文的一致性
5. 文本的流畅性

**重要要求**：
- 只输出你认为更正确的文本内容本身
- 不要添加任何前缀（如"版本A"、"版本B"、"我认为"等）
- 不要添加任何解释、评价或分析
- 不要添加任何标点符号以外的内容
- 直接输出文本，不要有任何额外的说明

请直接输出文本内容："""
    
    return prompt


def call_openai_api(prompt: str, 
                   model: str,
                   temperature: float,
                   max_tokens: int,
                   api_key: str) -> str:
    """
    调用OpenAI API
    
    注意：需要安装openai库: pip install openai
    """
    try:
        import openai
        
        openai.api_key = api_key
        
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个专业的中文文本校对助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content.strip()
    
    except ImportError:
        raise ImportError("请安装openai库: pip install openai")
    except Exception as e:
        raise Exception(f"OpenAI API调用失败: {e}")


def restore_correct_quotes(text: str, segment_a: str, segment_b: str, selected_version: str) -> str:
    """
    根据原文恢复正确的引号和换行符
    
    Args:
        text: LLM返回的文本（可能引号被错误转换或换行符被删除）
        segment_a: 原始文本A
        segment_b: 原始文本B
        selected_version: 选择的版本 "A" 或 "B"
    
    Returns:
        恢复正确引号和换行符后的文本
    """
    if not text or not selected_version:
        return text
    
    # 选择参考文本
    reference = segment_a if selected_version == "A" else segment_b
    if not reference:
        return text
    
    # 【关键修复】如果LLM删除了换行符，需要恢复
    # 检查：如果text比reference短很多，且主要差异是换行符，则使用原文
    from align import calculate_similarity
    text_no_newline = text.replace('\n', '')
    ref_no_newline = reference.replace('\n', '')
    
    # 如果去掉换行符后文本相似度很高，说明主要差异是换行符
    if calculate_similarity(text_no_newline, ref_no_newline) > 0.95:
        # 如果原文有换行符但返回文本没有（或数量差很多），直接使用原文
        text_newline_count = text.count('\n')
        ref_newline_count = reference.count('\n')
        if ref_newline_count > text_newline_count:
            # LLM可能删除了换行符，使用原文
            return reference
    
    # 定义引号字符（使用Unicode编码确保正确）
    chinese_left_double = '\u201c'  # "
    chinese_right_double = '\u201d'  # "
    chinese_left_single = '\u2018'  # '
    chinese_right_single = '\u2019'  # '
    english_double = chr(34)  # " (ASCII 34)
    english_single = chr(39)  # ' (ASCII 39)
    
    # 首先，去除text中的转义符（\）
    text = text.replace('\\' + english_double, english_double).replace('\\' + english_single, english_single)
    
    # 如果文本中没有英文引号，不需要处理
    if english_double not in text and english_single not in text:
        return text
    
    # 统计原文中的引号类型
    chinese_double_count = reference.count(chinese_left_double) + reference.count(chinese_right_double)
    english_double_count = reference.count(english_double)
    chinese_single_count = reference.count(chinese_left_single) + reference.count(chinese_right_single)
    english_single_count = reference.count(english_single)
    
    # 如果原文中中文双引号数量远大于英文双引号，则替换text中的英文双引号
    if chinese_double_count > english_double_count:
        # 智能替换：成对的 " 替换为 " 和 "
        result = []
        in_quote = False
        for char in text:
            if char == english_double:
                if not in_quote:
                    result.append(chinese_left_double)  # 左引号
                    in_quote = True
                else:
                    result.append(chinese_right_double)  # 右引号
                    in_quote = False
            else:
                result.append(char)
        text = ''.join(result)
    
    # 如果原文中中文单引号数量远大于英文单引号，则替换text中的英文单引号
    if chinese_single_count > english_single_count:
        # 成对的 ' 替换为 ' 和 '
        result = []
        in_quote = False
        for char in text:
            if char == english_single:
                if not in_quote:
                    result.append(chinese_left_single)  # 左引号
                    in_quote = True
                else:
                    result.append(chinese_right_single)  # 右引号
                    in_quote = False
            else:
                result.append(char)
        text = ''.join(result)
    
    return text


def extract_reason_from_response(response: str) -> str:
    """
    从LLM响应中提取原因说明
    
    Args:
        response: LLM原始响应
    
    Returns:
        提取的原因说明，如果未找到则返回空字符串
    """
    import re
    
    if not response:
        return ""
    
    # 多种模式尝试提取原因
    reason_patterns = [
        # JSON格式: "reason": "..."
        r'"reason"\s*:\s*"([^"]+)"',
        r'"reason"\s*:\s*\'([^\']+)\'',
        # 中文格式: 原因：...
        r'(?:reason|原因|理由)[：:]\s*["\']?([^"\'\n]+)["\']?',
        r'因为[：:]?\s*([^。\n]+)',
        # 其他常见格式
        r'选择.*?因为[：:]?\s*([^。\n]+)',
        r'原因[：:]?\s*([^。\n]+)',
        # 如果包含"更"、"较"等比较词，提取相关句子
        r'([^。\n]*(?:更|较|比较|相对)[^。\n]*(?:正确|规范|准确|合适|好)[^。\n]*)',
    ]
    
    for pattern in reason_patterns:
        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        if match:
            reason = match.group(1).strip()
            # 过滤掉太短或明显不是原因的内容
            if len(reason) > 5 and not reason.startswith(('{', '[', '"')):
                return reason
    
    return ""


def parse_llm_analysis(response: str, segment_a: str, segment_b: str) -> dict:
    """
    解析LLM返回的JSON格式分析结果
    
    Args:
        response: LLM原始返回
        segment_a: 原始文本A
        segment_b: 原始文本B
    
    Returns:
        包含selected_version, reason, text, raw_response的字典
    """
    import json
    import re
    
    analysis = {
        "selected_version": None,
        "reason": "",
        "text": "",
        "raw_response": response
    }
    
    # 尝试提取JSON
    try:
        # 移除markdown代码块标记
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        # 解析JSON
        data = json.loads(cleaned)
        analysis["selected_version"] = data.get("selected_version", "").upper()
        analysis["reason"] = data.get("reason", "").strip()
        text_content = data.get("text", "")
        
        # 处理text字段：可能是字符串、转义的JSON字符串或普通文本
        if text_content:
            text_content = str(text_content).strip()
            
            # 如果text字段是转义的JSON字符串（包含\n和selected_version）
            if "\\n" in text_content and "selected_version" in text_content:
                try:
                    # 尝试解析转义的JSON字符串
                    # 方法1：如果是被引号包裹的字符串，先去掉引号
                    if text_content.startswith('"') and text_content.endswith('"'):
                        unquoted = text_content[1:-1]
                        # 处理转义字符（不处理引号，后面统一修复）
                        try:
                            unescaped = unquoted.encode('latin1').decode('unicode_escape')
                        except:
                            unescaped = unquoted.replace('\\n', '\n').replace('\\\\', '\\')
                    else:
                        # 直接处理转义字符（不处理引号，后面统一修复）
                        try:
                            unescaped = text_content.encode('latin1').decode('unicode_escape')
                        except:
                            unescaped = text_content.replace('\\n', '\n').replace('\\\\', '\\')
                    
                    # 移除markdown标记
                    if unescaped.startswith("```json"):
                        unescaped = unescaped[7:]
                    elif unescaped.startswith("```"):
                        unescaped = unescaped[3:]
                    if unescaped.endswith("```"):
                        unescaped = unescaped[:-3]
                    unescaped = unescaped.strip()
                    
                    # 解析内层JSON
                    if unescaped.startswith("{"):
                        inner_data = json.loads(unescaped)
                        if "text" in inner_data and inner_data["text"]:
                            text_content = str(inner_data["text"]).strip()
                            # 如果内层text还是JSON，继续清理
                            if text_content.startswith("{") or text_content.startswith("```"):
                                text_content = clean_llm_response(text_content, segment_a, segment_b)
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError, AttributeError, KeyError) as e:
                    # 解析失败，使用clean_llm_response清理
                    text_content = clean_llm_response(text_content, segment_a, segment_b)
            
            # 如果text字段直接是JSON格式（不是转义的）
            elif text_content.startswith("{") or text_content.startswith("```"):
                text_content = clean_llm_response(text_content, segment_a, segment_b)
        
        analysis["text"] = text_content
        
        # 如果reason为空，尝试从原始响应中提取
        if not analysis["reason"]:
            analysis["reason"] = extract_reason_from_response(response)
        
        # 如果text为空或无效，尝试从原始响应中提取
        if not analysis["text"] or len(analysis["text"]) < 10:
            analysis["text"] = clean_llm_response(response, segment_a, segment_b)
        
        # 如果仍然没有reason，生成一个默认说明
        if not analysis["reason"] and analysis["selected_version"]:
            analysis["reason"] = f"选择版本{analysis['selected_version']}，基于标点符号、文字准确性和上下文一致性判断"
        
        # 【关键修复】根据选择的版本，恢复正确的引号
        if analysis["text"] and analysis["selected_version"]:
            analysis["text"] = restore_correct_quotes(analysis["text"], segment_a, segment_b, analysis["selected_version"])
        
        return analysis
    except (json.JSONDecodeError, ValueError):
        # JSON解析失败，尝试从文本中提取信息
        # 查找"selected_version"或"选择版本"等关键词
        version_match = re.search(r'(?:selected_version|选择版本|版本)[：:]\s*["\']?([AB])["\']?', response, re.IGNORECASE)
        if version_match:
            analysis["selected_version"] = version_match.group(1).upper()
        
        # 查找原因
        analysis["reason"] = extract_reason_from_response(response)
        
        # 提取文本内容
        analysis["text"] = clean_llm_response(response, segment_a, segment_b)
        
        # 如果无法确定版本，尝试通过文本相似度判断
        if not analysis["selected_version"]:
            from align import calculate_similarity
            sim_a = calculate_similarity(analysis["text"], segment_a)
            sim_b = calculate_similarity(analysis["text"], segment_b)
            if sim_a > sim_b and sim_a > 0.7:
                analysis["selected_version"] = "A"
            elif sim_b > sim_a and sim_b > 0.7:
                analysis["selected_version"] = "B"
        
        # 【关键修复】根据选择的版本，恢复正确的引号
        if analysis["text"] and analysis["selected_version"]:
            analysis["text"] = restore_correct_quotes(analysis["text"], segment_a, segment_b, analysis["selected_version"])
        
        return analysis


def clean_llm_response(response: str, segment_a: str, segment_b: str) -> str:
    """
    清理LLM返回的结果，提取出实际的文本内容
    
    Args:
        response: LLM原始返回
        segment_a: 原始文本A（用于匹配）
        segment_b: 原始文本B（用于匹配）
    
    Returns:
        清理后的文本
    """
    import re
    import json
    
    if not response:
        return response
    
    cleaned = response.strip()
    
    # 如果响应是JSON格式，尝试提取text字段
    if cleaned.startswith("{") or cleaned.startswith("```json") or cleaned.startswith("```"):
        try:
            # 移除markdown代码块标记
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            elif cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            # 尝试解析JSON
            data = json.loads(cleaned)
            # 如果JSON中有text字段，使用它
            if "text" in data and data["text"]:
                text_content = str(data["text"]).strip()
                # 如果text字段本身还是JSON字符串，递归清理
                if text_content.startswith("{") or text_content.startswith("```"):
                    return clean_llm_response(text_content, segment_a, segment_b)
                # 如果text字段包含转义的JSON字符串（如包含\n和selected_version）
                if "\\n" in text_content and ("selected_version" in text_content or "text" in text_content):
                    # 尝试解析转义的JSON字符串
                    try:
                        # 先尝试直接解析
                        if text_content.startswith('"') and text_content.endswith('"'):
                            # 可能是被引号包裹的JSON字符串
                            unquoted = text_content[1:-1]
                            # 处理转义字符
                            unescaped = unquoted.encode().decode('unicode_escape')
                            if unescaped.startswith("{"):
                                nested_data = json.loads(unescaped)
                                if "text" in nested_data and nested_data["text"]:
                                    return str(nested_data["text"]).strip()
                        # 尝试直接解析（如果已经是JSON格式）
                        if text_content.startswith("{"):
                            nested_data = json.loads(text_content)
                            if "text" in nested_data and nested_data["text"]:
                                return str(nested_data["text"]).strip()
                    except (json.JSONDecodeError, ValueError, AttributeError, UnicodeDecodeError):
                        # 解析失败，继续使用原文本
                        pass
                return text_content
        except (json.JSONDecodeError, ValueError, KeyError):
            # JSON解析失败，继续使用原来的清理逻辑
            pass
    
    # 移除常见的前缀
    prefixes_to_remove = [
        r'^版本[AB]：?\s*',
        r'^版本[AB]更正确[。.]?\s*',
        r'^我认为版本[AB]更正确[。.]?\s*',
        r'^推荐版本[AB][：:]?\s*',
        r'^更正确的版本是[AB][：:]?\s*',
    ]
    
    for pattern in prefixes_to_remove:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
    
    # 移除常见的后缀解释
    # 匹配类似"这个版本在..."这样的解释性文字
    explanation_patterns = [
        r'\n.*这个版本.*',
        r'\n.*因为.*',
        r'\n.*原因是.*',
        r'\n.*考虑.*',
        r'\n.*标点符号.*',
        r'\n.*叙述风格.*',
        r'\n.*符合上下文.*',
    ]
    
    for pattern in explanation_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.DOTALL)
    
    # 如果清理后的结果与原始文本A或B高度相似，直接返回
    # 否则尝试提取最长的连续文本段落
    cleaned = cleaned.strip()
    
    # 如果结果仍然包含"版本A"或"版本B"这样的标记，尝试提取后面的内容
    if '版本A' in cleaned or '版本B' in cleaned:
        # 尝试提取冒号或换行后的内容
        match = re.search(r'版本[AB][：:]\s*(.+?)(?:\n\n|$)', cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
    
    # 如果清理后的文本与原始文本A或B非常相似（相似度>0.9），直接返回
    # 否则，如果结果太短或包含太多解释性文字，尝试从原始文本中选择
    from align import calculate_similarity
    
    sim_a = calculate_similarity(cleaned, segment_a)
    sim_b = calculate_similarity(cleaned, segment_b)
    
    # 如果清理后的结果与某个原始文本高度相似，使用它
    if sim_a > 0.9:
        return segment_a
    elif sim_b > 0.9:
        return segment_b
    elif sim_a > sim_b and sim_a > 0.5:
        # 如果与A更相似，但相似度不够高，可能是LLM修改了文本，返回清理后的结果
        return cleaned
    elif sim_b > sim_a and sim_b > 0.5:
        return cleaned
    
    # 如果清理后的文本太短（少于原始文本的50%），可能是提取失败
    # 尝试直接匹配原始文本
    if len(cleaned) < min(len(segment_a), len(segment_b)) * 0.5:
        # 返回与清理结果更相似的原始文本
        return segment_a if sim_a > sim_b else segment_b
    
    return cleaned.strip()


def call_zhipuai_api(prompt: str,
                     model: str,
                     temperature: float,
                     max_tokens: int,
                     api_key: str) -> str:
    """
    调用智谱AI API
    
    注意：需要安装zhipuai库: pip install zhipuai
    或者使用requests库进行自定义URL调用
    """
    import config
    
    # 获取API base URL
    api_base = getattr(config, 'ZHIPUAI_API_BASE', None)
    custom_url = getattr(config, 'ZHIPUAI_CUSTOM_URL', None)
    
    # 如果配置了自定义URL，使用requests直接调用
    if custom_url:
        import config as cfg
        if cfg.VERBOSE:
            print(f"      [ZhipuAI] 使用自定义URL: {custom_url}")
        return call_zhipuai_custom_url(prompt, api_key, custom_url, temperature, max_tokens)
    
    # 否则使用标准的zhipuai库
    try:
        import zhipuai
        import config as cfg
        
        if cfg.VERBOSE:
            print(f"      [ZhipuAI] 使用标准zhipuai库")
        
        # 初始化智谱AI客户端
        client = zhipuai.ZhipuAI(api_key=api_key)
        
        # 如果配置了自定义API base，尝试设置（某些版本可能不支持）
        if api_base and hasattr(client, 'base_url'):
            client.base_url = api_base
        
        # 调用API
        model_name = model if model else getattr(config, 'ZHIPUAI_MODEL', 'glm-4')
        timeout = getattr(config, 'LLM_TIMEOUT', 60)
        
        if cfg.VERBOSE:
            print(f"      [ZhipuAI] 调用模型: {model_name}, 超时: {timeout}秒")
        
        # 注意：zhipuai库可能不支持timeout参数，这里先尝试调用
        # 如果超时，会在外层捕获
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的中文文本校对助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        result = response.choices[0].message.content.strip()
        if cfg.VERBOSE:
            print(f"      [ZhipuAI] API调用成功")
        
        return result
    
    except ImportError:
        # 如果没有zhipuai库，尝试使用requests
        if custom_url:
            try:
                return call_zhipuai_custom_url(prompt, api_key, custom_url, temperature, max_tokens)
            except Exception as e:
                raise ImportError(f"请安装zhipuai库: pip install zhipuai。自定义URL调用也失败: {e}")
        raise ImportError("请安装zhipuai库: pip install zhipuai 或 requests库: pip install requests")
    except Exception as e:
        # 如果标准API调用失败，尝试自定义URL（但不抛出异常，让调用者决定如何处理）
        if custom_url:
            try:
                return call_zhipuai_custom_url(prompt, api_key, custom_url, temperature, max_tokens)
            except Exception as e2:
                # 如果自定义URL也失败，抛出原始异常
                raise Exception(f"智谱AI API调用失败: {e}。自定义URL调用也失败: {e2}")
        raise Exception(f"智谱AI API调用失败: {e}")


def call_zhipuai_custom_url(prompt: str,
                            api_key: str,
                            api_url: str,
                            temperature: float,
                            max_tokens: int) -> str:
    """
    使用自定义URL调用智谱AI API（使用requests库）
    
    Args:
        prompt: 提示词
        api_key: API密钥
        api_url: API URL
        temperature: 温度参数
        max_tokens: 最大token数
    
    Returns:
        API响应文本
    """
    try:
        import requests
        import json
        
        # 构建请求头
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        }
        
        # 构建请求体
        # 注意：根据实际的API格式调整，这里使用通用的chat completions格式
        payload = {
            'model': 'glm-4',
            'messages': [
                {"role": "system", "content": "你是一个专业的中文文本校对助手。"},
                {"role": "user", "content": prompt}
            ],
            'temperature': temperature,
            'max_tokens': max_tokens
        }
        
        # 如果URL是资源包管理页面，可能需要转换为实际的API endpoint
        # 尝试标准的chat completions endpoint
        if '/finance-center/resource-package/package-mgmt' in api_url:
            # 转换为标准的API endpoint
            api_url = 'https://open.bigmodel.cn/api/paas/v4/chat/completions'
        
        # 禁用代理（如果网络环境有代理问题）
        proxies = {
            'http': None,
            'https': None
        }
        
        # 获取超时配置
        import config as cfg
        timeout = getattr(cfg, 'LLM_TIMEOUT', 60)
        
        # 发送请求
        try:
            response = requests.post(
                api_url, 
                json=payload, 
                headers=headers, 
                timeout=timeout,
                proxies=proxies
            )
        except requests.exceptions.ProxyError:
            # 如果代理错误，尝试不使用proxies参数
            response = requests.post(
                api_url, 
                json=payload, 
                headers=headers, 
                timeout=timeout
            )
        except requests.exceptions.Timeout:
            raise Exception(f"API调用超时（超过{timeout}秒）")
        
        if response.status_code == 200:
            result = response.json()
            # 根据实际API响应格式提取文本
            if 'choices' in result and len(result['choices']) > 0:
                return result['choices'][0]['message']['content'].strip()
            elif 'data' in result:
                return str(result['data']).strip()
            else:
                return response.text.strip()
        else:
            raise Exception(f"API请求失败，状态码：{response.status_code}，响应：{response.text}")
    
    except ImportError:
        raise ImportError("请安装requests库: pip install requests")
    except Exception as e:
        raise Exception(f"自定义URL API调用失败: {e}")


def call_dashscope_api(prompt: str,
                      model: str,
                      temperature: float,
                      max_tokens: int,
                      api_key: str) -> str:
    """
    调用阿里云DashScope API
    
    注意：需要安装dashscope库: pip install dashscope
    """
    try:
        import dashscope
        
        dashscope.api_key = api_key
        
        response = dashscope.Generation.call(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        if response.status_code == 200:
            return response.output.text.strip()
        else:
            raise Exception(f"DashScope API错误: {response.message}")
    
    except ImportError:
        raise ImportError("请安装dashscope库: pip install dashscope")
    except Exception as e:
        raise Exception(f"DashScope API调用失败: {e}")

