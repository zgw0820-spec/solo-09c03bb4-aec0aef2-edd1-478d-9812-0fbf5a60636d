"""产线粘贴文本解析器。

支持的每行格式（产线名在前，特征向量在后）：
  SMT-A1,0.12,-0.34,...,0.56      # 逗号分隔整行
  SMT-A1 0.12 -0.34 ...           # 空白分隔
  SMT-A1: 0.12, -0.34, ...        # 产线名后带冒号/等号
  贴片一线 0.12,0.34              # 中文产线名同样支持
  # 注释行（# 或 // 开头）与空行忽略

解析是逐行独立的：任何一行格式错误都只产生该行的失败结果，
不会影响同批其他行，也不会抛出异常中断整批。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# 数值字面量：整数、小数、科学计数法（含正负号）
_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# 产线名与向量之间允许的分隔符（仅在“无空白单 token”情况下使用）
_NAME_SPLIT_RE = re.compile(r"[,;，；:：=]")
_NAME_STRIP_CHARS = " \t\r\n:,=：，；;"
_NUMERIC_NAME_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


@dataclass
class ParsedRow:
    """一行解析结果。features 为 None 表示该行解析失败（error_code 非空）。"""

    seq: int  # 1-based 序号，仅统计非空、非注释行，与返回 rows 数组下标一一对应
    raw: str
    line: Optional[str]
    features: Optional[list[float]]
    error_code: Optional[str] = None
    error: Optional[str] = None


def _fail(seq: int, raw: str, line: Optional[str], code: str, message: str) -> ParsedRow:
    return ParsedRow(seq=seq, raw=raw, line=line, features=None, error_code=code, error=message)


def parse_paste_text(text: str, feature_dim: int) -> list[ParsedRow]:
    """把粘贴文本解析为 ParsedRow 列表（保持原行序）。"""
    rows: list[ParsedRow] = []
    seq = 0

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        seq += 1

        name: Optional[str] = None
        vector_part = ""

        ws_tokens = stripped.split()
        if len(ws_tokens) >= 2:
            # 形如 “产线名 数值 ...”：第一个空白 token 是产线名，其余都是向量部分
            name = ws_tokens[0].strip(_NAME_STRIP_CHARS)
            first_len = len(ws_tokens[0])
            # 找到第一个 token 在原串中的结束位置，保留剩余原文（分隔符无所谓，正则抽数）
            vector_part = stripped[first_len:]
        else:
            # 整行没有空白：按逗号/分号/冒号等切出“产线名 + 向量”
            parts = _NAME_SPLIT_RE.split(stripped, maxsplit=1)
            if len(parts) == 2:
                name = parts[0].strip(_NAME_STRIP_CHARS)
                vector_part = parts[1]
            else:
                name = stripped.strip(_NAME_STRIP_CHARS)
                vector_part = ""

        if not name:
            rows.append(
                _fail(seq, raw_line, None, "PARSE_LINE_NAME_MISSING",
                      "未能识别产线名：每行需以产线名开头，后跟特征向量")
            )
            continue

        if _NUMERIC_NAME_RE.match(name):
            rows.append(
                _fail(seq, raw_line, name, "PARSE_LINE_NAME_MISSING",
                      f"首段 '{name}' 是纯数字，疑似缺少产线名（应为“产线名 + 向量”）")
            )
            continue

        tokens = _NUMBER_RE.findall(vector_part)
        if not tokens:
            rows.append(
                _fail(seq, raw_line, name, "PARSE_NO_VALUES",
                      "产线名后没有找到特征向量数值（每行需要 16 个浮点数）")
            )
            continue

        try:
            values = [float(tok) for tok in tokens]
        except ValueError as exc:  # 理论上正则已保证，双保险
            rows.append(_fail(seq, raw_line, name, "PARSE_INVALID_NUMBER", f"数值解析失败: {exc}"))
            continue

        if len(values) != feature_dim:
            rows.append(
                _fail(
                    seq, raw_line, name, "PARSE_DIM_MISMATCH",
                    f"特征维度为 {len(values)}，底模要求 {feature_dim} 维；请检查是否漏写/多写数值",
                )
            )
            continue

        rows.append(ParsedRow(seq=seq, raw=raw_line, line=name, features=values))

    return rows


def rows_from_json(rows: list[dict], feature_dim: int) -> list[ParsedRow]:
    """把 JSON API 的 {line, features} 行转换成 ParsedRow，同样逐行隔离错误。"""
    parsed: list[ParsedRow] = []
    for seq, item in enumerate(rows, start=1):
        raw_line = str(item)
        line = item.get("line")
        line = str(line).strip() if line is not None else ""
        features = item.get("features")

        if not line:
            parsed.append(_fail(seq, raw_line, None, "PARSE_LINE_NAME_MISSING", "该行缺少 line（产线名）"))
            continue
        if not isinstance(features, list):
            parsed.append(_fail(seq, raw_line, line, "PARSE_NO_VALUES",
                                "该行缺少 features 数组（应为 16 个数字）"))
            continue
        try:
            values = [float(v) for v in features]
        except (TypeError, ValueError) as exc:
            parsed.append(_fail(seq, raw_line, line, "PARSE_INVALID_NUMBER",
                                f"features 中存在无法转为浮点数的值: {exc}"))
            continue
        if len(values) != feature_dim:
            parsed.append(_fail(seq, raw_line, line, "PARSE_DIM_MISMATCH",
                                f"特征维度为 {len(values)}，底模要求 {feature_dim} 维"))
            continue
        parsed.append(ParsedRow(seq=seq, raw=raw_line, line=line, features=values))
    return parsed
