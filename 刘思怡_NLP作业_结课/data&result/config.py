# -*- coding: utf-8 -*-
"""
配置文件：集中管理所有参数和选项
"""

# 文件路径配置
DEFAULT_FILE_A = "data/0101水浒全传.txt"
DEFAULT_FILE_B = "data/水浒传(120回).txt"
DEFAULT_OUTPUT_FILE = "output/校对结果.txt"
DEFAULT_DIFF_LOG = "output/差异日志.json"

# 文本预处理配置
NORMALIZE_WHITESPACE = True  # 统一空白符
NORMALIZE_PUNCTUATION = True  # 统一标点符号
NORMALIZE_QUOTES = True  # 统一引号
REMOVE_EXTRA_BLANK_LINES = False  # 是否移除多余空行（保留段落结构）

# 对齐算法配置
CHAPTER_PATTERN = r'第[一二三四五六七八九十百]+回\s+[^\n]+'  # 章节标题正则
ALIGNMENT_WINDOW_SIZE = 1000  # 滚动窗口大小（字符数）
SIMILARITY_THRESHOLD = 0.98  # 相似度阈值，超过此值认为相同（需要很高的相似度才判定为相同）
MIN_SEGMENT_LENGTH = 10  # 最小段落长度

# 冲突解析配置
USE_LLM = False  # 是否使用LLM进行冲突解析
LLM_PROVIDER = "zhipuai"  # LLM提供商: "openai", "dashscope", "zhipuai"
LLM_MODEL = "glm-4"  # LLM模型名称（zhipuai使用glm-4）
LLM_TEMPERATURE = 0.3  # LLM温度参数
LLM_MAX_TOKENS = 500  # LLM最大输出token数
LLM_TIMEOUT = 60  # LLM API调用超时时间（秒）
CONTEXT_LENGTH = 200  # 上下文长度（字符数）

# 统计方法配置
USE_FREQUENCY_ANALYSIS = True  # 使用词频分析
USE_PUNCTUATION_RULES = True  # 使用标点规则

# 输出配置
SAVE_DIFF_LOG = True  # 是否保存差异日志
VERBOSE = True  # 是否输出详细信息

# LLM API配置（如果使用）
# 注意：需要在环境变量中设置API密钥，或在此处配置
OPENAI_API_KEY = None  # 从环境变量读取
DASHSCOPE_API_KEY = None  # 从环境变量读取

# 智谱AI配置
ZHIPUAI_API_KEY = "YOUR_API_KEY"  # 智谱AI API密钥
ZHIPUAI_API_BASE = "YOUR_API_BASE"  # 智谱AI API基础URL
ZHIPUAI_CUSTOM_URL = "YOUR_CUSTOM_URL"  # 自定义API URL（如果提供）
ZHIPUAI_MODEL = "glm-4"  # 默认使用GLM-4模型

