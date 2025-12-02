#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
主程序：文本对照校对工具
"""

import argparse
import json
import os
import sys
from pathlib import Path

import config
from preprocess import normalize_text, split_by_chapter, clean_text
from align import align_chapters, align_segments
from compose import merge_aligned_segments, validate_output


def load_text(file_path: str) -> str:
    """
    加载文本文件
    
    Args:
        file_path: 文件路径
    
    Returns:
        文本内容
    """
    try:
        # 尝试多种编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"无法读取文件 {file_path}，尝试了多种编码都失败")
    
    except FileNotFoundError:
        raise FileNotFoundError(f"文件不存在: {file_path}")


def save_text(text: str, file_path: str):
    """
    保存文本文件
    
    Args:
        text: 文本内容
        file_path: 文件路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(text)


def save_diff_log(diff_log: list, file_path: str):
    """
    保存差异日志
    
    Args:
        diff_log: 差异日志列表
        file_path: 文件路径
    """
    os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(diff_log, f, ensure_ascii=False, indent=2)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='文本对照校对工具：根据两个有差异的文本生成相对正确的校对文本'
    )
    
    parser.add_argument(
        '--file-a',
        type=str,
        default=config.DEFAULT_FILE_A,
        help=f'文本A的文件路径（默认: {config.DEFAULT_FILE_A}）'
    )
    
    parser.add_argument(
        '--file-b',
        type=str,
        default=config.DEFAULT_FILE_B,
        help=f'文本B的文件路径（默认: {config.DEFAULT_FILE_B}）'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=config.DEFAULT_OUTPUT_FILE,
        help=f'输出文件路径（默认: {config.DEFAULT_OUTPUT_FILE}）'
    )
    
    parser.add_argument(
        '--diff-log',
        type=str,
        default=config.DEFAULT_DIFF_LOG,
        help=f'差异日志文件路径（默认: {config.DEFAULT_DIFF_LOG}）'
    )
    
    parser.add_argument(
        '--llm',
        type=str,
        choices=['on', 'off'],
        default='off',
        help='是否使用LLM解析冲突（默认: off）'
    )
    
    parser.add_argument(
        '--no-normalize',
        action='store_true',
        help='禁用文本规范化'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=None,  # 允许None，使用config中的默认值
        help='输出详细信息（默认：根据config.VERBOSE）'
    )
    
    args = parser.parse_args()
    
    # 更新配置
    config.USE_LLM = (args.llm == 'on')
    # 如果没有指定verbose，使用config中的默认值
    if args.verbose is not None:
        config.VERBOSE = args.verbose
    # 否则保持config.VERBOSE的默认值（True）
    
    if config.VERBOSE:
        print("=" * 60)
        print("文本对照校对工具")
        print("=" * 60)
        print(f"文本A: {args.file_a}")
        print(f"文本B: {args.file_b}")
        print(f"输出文件: {args.output}")
        print(f"使用LLM: {config.USE_LLM}")
        print("=" * 60)
    
    try:
        # 1. 加载文本
        if config.VERBOSE:
            print("\n[1/5] 加载文本文件...")
        
        text_a = load_text(args.file_a)
        text_b = load_text(args.file_b)
        
        if config.VERBOSE:
            print(f"  文本A长度: {len(text_a)} 字符")
            print(f"  文本B长度: {len(text_b)} 字符")
        
        # 2. 预处理（只做最基本的清理，保留所有差异）
        if config.VERBOSE:
            print("\n[2/5] 预处理文本...")
            print("  注意：只清理零宽字符和统一换行符，完全保留原始文本的所有特征")
            print("  标点、空白、引号的差异正是需要校对的内容")
        
        # 只做最基本的清理：移除零宽字符、统一换行符
        text_a = clean_text(text_a)
        text_b = clean_text(text_b)
        
        # ⚠️ 不做任何规范化！
        # 不统一标点（保留 , vs ，的差异）
        # 不统一空白（保留空格、tab的差异）
        # 不统一引号（保留 " vs "的差异）
        # 这些差异都是需要让LLM判断哪个正确的
        
        # 3. 章节对齐
        if config.VERBOSE:
            print("\n[3/5] 对齐章节...")
        
        chapters_a = split_by_chapter(text_a, config.CHAPTER_PATTERN)
        chapters_b = split_by_chapter(text_b, config.CHAPTER_PATTERN)
        
        if config.VERBOSE:
            print(f"  文本A章节数: {len(chapters_a)}")
            print(f"  文本B章节数: {len(chapters_b)}")
        
        aligned_chapters = align_chapters(chapters_a, chapters_b)
        
        if config.VERBOSE:
            print(f"  对齐后章节对数: {len(aligned_chapters)}")
        
        # 4. 段落对齐和冲突解析
        if config.VERBOSE:
            print("\n[4/5] 对齐段落并解析冲突...")
        
        all_aligned_segments = []
        total_differences = 0
        
        for i, chapter_pair in enumerate(aligned_chapters):
            if config.VERBOSE and (i + 1) % 10 == 0:
                print(f"  处理章节 {i + 1}/{len(aligned_chapters)}...")
            
            if chapter_pair["a"] is None:
                # 只在B中存在
                title_b, content_b = chapter_pair["b"]
                all_aligned_segments.append({
                    "a": None,
                    "b": content_b,
                    "type": "only_b"
                })
            elif chapter_pair["b"] is None:
                # 只在A中存在
                title_a, content_a = chapter_pair["a"]
                all_aligned_segments.append({
                    "a": content_a,
                    "b": None,
                    "type": "only_a"
                })
            else:
                # 两个版本都存在，进行段落对齐
                title_a, content_a = chapter_pair["a"]
                title_b, content_b = chapter_pair["b"]
                
                segments = align_segments(
                    content_a,
                    content_b,
                    config.ALIGNMENT_WINDOW_SIZE,
                    config.SIMILARITY_THRESHOLD
                )
                
                # 统计差异
                for seg in segments:
                    if seg.get("type") == "different":
                        total_differences += 1
                
                all_aligned_segments.extend(segments)
        
        if config.VERBOSE:
            print(f"  发现差异段落数: {total_differences}")
        
        # 5. 合成最终文本
        if config.VERBOSE:
            print("\n[5/5] 合成最终文本...")
        
        final_text, diff_log = merge_aligned_segments(
            all_aligned_segments,
            config.USE_LLM,
            config.CONTEXT_LENGTH
        )
        
        # 6. 验证输出
        validation_result = validate_output(final_text)
        
        if config.VERBOSE:
            print(f"\n验证结果:")
            print(f"  文本长度: {validation_result['text_length']} 字符")
            print(f"  中文字符数: {validation_result['char_count']}")
            if validation_result['valid']:
                print(f"  ✓ 文本验证通过")
            else:
                print(f"  ⚠ 发现 {len(validation_result['issues'])} 个问题:")
                for issue in validation_result['issues']:
                    print(f"    - {issue}")
        
        # 7. 保存结果
        save_text(final_text, args.output)
        
        if config.SAVE_DIFF_LOG:
            save_diff_log(diff_log, args.diff_log)
            if config.VERBOSE:
                print(f"\n差异日志已保存到: {args.diff_log}")
        
        # 无论是否verbose，都输出完成信息
        print(f"\n✓ 校对完成！结果已保存到: {args.output}")
        if config.SAVE_DIFF_LOG:
            print(f"✓ 差异日志已保存到: {args.diff_log}")
        if config.VERBOSE:
            print("=" * 60)
    
    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        import traceback
        if config.VERBOSE:
            traceback.print_exc()
        else:
            print("提示：使用 --verbose 参数查看详细错误信息", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

