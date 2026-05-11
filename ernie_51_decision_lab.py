# -*- coding: utf-8 -*-
"""
ERNIE-5.1 Decision Lab

Cloud usage:
1. Put your AI Studio API key in API_KEY below.
2. Run: pip install -r requirements.txt
3. Run: python ernie_51_decision_lab.py "your decision question"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any

from openai import OpenAI


# Fill this in when running in a cloud notebook or online IDE.
# Example: API_KEY = "xxxxxxxxxxxxxxxx"
API_KEY = ""

MODEL = "ernie-5.1"
BASE_URL = "https://aistudio.baidu.com/llm/lmapi/v3"
DEFAULT_TOPIC = "一家中国制造企业是否应该在 2026 年引入 AI 质检和预测性维护？"


@dataclass(frozen=True)
class Expert:
    key: str
    name: str
    focus: str
    output_file: str


EXPERTS = [
    Expert(
        key="policy_legal",
        name="政策与法律合规专家",
        focus="政策、法律、监管、数据合规、行业准入、政府事务风险",
        output_file="01_policy_legal.md",
    ),
    Expert(
        key="business_finance",
        name="商业与财务专家",
        focus="市场机会、成本收益、ROI、组织影响、运营指标、预算假设",
        output_file="02_business_finance.md",
    ),
    Expert(
        key="tech_architect",
        name="软件与 IT 架构专家",
        focus="系统架构、数据链路、模型接入、安全、集成、里程碑和工程风险",
        output_file="03_tech_architecture.md",
    ),
    Expert(
        key="risk_auditor",
        name="风险审计专家",
        focus="反方论证、失败模式、关键假设、红队问题、人工复核清单",
        output_file="04_risk_audit.md",
    ),
]


SCORE_DIMENSIONS = {
    "战略匹配": 0.18,
    "商业回报": 0.18,
    "合规可控": 0.16,
    "技术可行": 0.16,
    "数据成熟度": 0.12,
    "组织准备度": 0.10,
    "实施风险": 0.10,
}


def build_client() -> OpenAI:
    api_key = API_KEY.strip()
    if not api_key:
        api_key = os.getenv("BAIDU_AI_STUDIO_API_KEY", "7b97b5e65d1248169aab2d56f67d2b0fbcb146a2").strip()
    if not api_key:
        api_key = os.getenv("AISTUDIO_API_KEY", "7b97b5e65d1248169aab2d56f67d2b0fbcb146a2").strip()
    if not api_key:
        raise RuntimeError(
            '请先在 ernie_51_decision_lab.py 顶部填写 API_KEY = "你的 AI Studio API Key"。'
        )

    return OpenAI(api_key=api_key, base_url=BASE_URL)


def create_run_dir(output_dir: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"ernie_51_decision_lab_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_text(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def call_ernie(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    enable_web_search: bool,
    temperature: float = 0.2,
) -> str:
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        stream=True,
        temperature=temperature,
        extra_body={"web_search": {"enable": enable_web_search}},
        max_completion_tokens=65536,
    )

    chunks: list[str] = []
    for chunk in completion:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        content = getattr(delta, "reasoning_content", None) or getattr(delta, "content", None)
        if not content:
            continue

        print(content, end="", flush=True)
        chunks.append(content)

    print("\n")
    return "".join(chunks).strip()


def stage_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def build_case_brief(client: OpenAI, topic: str, enable_web_search: bool) -> str:
    stage_header("Stage 1/6: 事实简报")
    system_prompt = """
    你是企业战略研究员。你的任务是先把决策问题拆清楚，而不是直接下结论。
    必须区分：已知事实、需要联网确认的信息、合理假设、关键不确定性。
    不要编造具体政策、法条、新闻、市场数据来源。
    """
    user_prompt = f"""
    决策议题：
    {topic}

    请输出一份事实简报，包含：
    1. 决策问题重述
    2. 业务场景拆解
    3. 已知事实
    4. 联网检索到的信息或未检索到的信息
    5. 为后续分析设定的关键假设
    6. 必须人工复核的信息
    """
    return call_ernie(client, system_prompt, user_prompt, enable_web_search)


def run_expert_review(
    client: OpenAI,
    topic: str,
    case_brief: str,
    expert: Expert,
    enable_web_search: bool,
) -> str:
    stage_header(f"Stage 2/6: {expert.name}")
    system_prompt = f"""
    你是{expert.name}。
    你的关注重点：{expert.focus}。
    你必须提出明确判断、关键证据、主要风险、可执行建议。
    如果证据不足，明确写出“不足在哪里”，并给出需要人工复核的清单。
    """
    user_prompt = f"""
    决策议题：
    {topic}

    事实简报：
    {case_brief}

    请从你的专家角色出发输出分析，结构为：
    # 角色结论
    # 支撑依据
    # 风险与约束
    # 可执行建议
    # 需要人工复核的问题
    """
    return call_ernie(client, system_prompt, user_prompt, enable_web_search)


def run_cross_examination(client: OpenAI, topic: str, case_brief: str, reviews: dict[str, str]) -> str:
    stage_header("Stage 3/6: 交叉质询")
    system_prompt = """
    你是董事会质询主持人。你的任务不是重复报告，而是找出冲突、薄弱假设和高风险盲点。
    输出必须尖锐、具体、可操作。
    """
    review_text = "\n\n".join(f"## {key}\n{value}" for key, value in reviews.items())
    user_prompt = f"""
    决策议题：
    {topic}

    事实简报：
    {case_brief}

    四位专家分析：
    {review_text}

    请输出：
    # 主要分歧
    # 最脆弱的 10 个假设
    # 必须追问管理层的 10 个问题
    # 如果项目失败，最可能的 5 条路径
    # 如何降低失败概率
    """
    return call_ernie(client, system_prompt, user_prompt, enable_web_search=False)


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else text
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(raw[start : end + 1])


def run_scorecard(
    client: OpenAI,
    topic: str,
    case_brief: str,
    reviews: dict[str, str],
    cross_exam: str,
) -> dict[str, Any]:
    stage_header("Stage 4/6: 结构化评分")
    system_prompt = """
    你是投资委员会评分模型。只输出 JSON，不要输出 Markdown，不要解释 JSON 之外的内容。
    所有 score 使用 0 到 100 的整数。weighted_score = score * weight。
    """
    dimensions_json = json.dumps(SCORE_DIMENSIONS, ensure_ascii=False, indent=2)
    review_text = "\n\n".join(f"## {key}\n{value}" for key, value in reviews.items())
    user_prompt = f"""
    决策议题：
    {topic}

    评分维度与权重：
    {dimensions_json}

    事实简报：
    {case_brief}

    专家分析：
    {review_text}

    交叉质询：
    {cross_exam}

    请输出 JSON，格式必须为：
    {{
      "topic": "...",
      "recommendation": "go | conditional_go | no_go",
      "total_score": 0,
      "dimensions": [
        {{
          "name": "战略匹配",
          "weight": 0.18,
          "score": 0,
          "weighted_score": 0,
          "reason": "..."
        }}
      ],
      "top_risks": ["..."],
      "gating_conditions": ["..."],
      "next_30_days": ["..."]
    }}
    """
    raw = call_ernie(client, system_prompt, user_prompt, enable_web_search=False)
    data = extract_json(raw)
    normalize_scorecard(data)
    return data


def normalize_scorecard(data: dict[str, Any]) -> None:
    dimensions = data.get("dimensions", [])
    total = 0.0
    for item in dimensions:
        weight = float(item.get("weight", 0))
        score = int(item.get("score", 0))
        weighted = round(score * weight, 2)
        item["weighted_score"] = weighted
        total += weighted
    data["total_score"] = round(total, 2)


def run_final_report(
    client: OpenAI,
    topic: str,
    case_brief: str,
    reviews: dict[str, str],
    cross_exam: str,
    scorecard: dict[str, Any],
) -> str:
    stage_header("Stage 5/6: 最终合成报告")
    system_prompt = """
    你是董事会级别的中文决策报告写作者。
    你必须整合多角色分析，给出可执行结论。不要堆砌过程，要形成最终报告。
    所有数字必须说明假设。不得编造法条、政策编号、新闻或数据来源。
    """
    review_text = "\n\n".join(f"## {key}\n{value}" for key, value in reviews.items())
    scorecard_json = json.dumps(scorecard, ensure_ascii=False, indent=2)
    user_prompt = f"""
    决策议题：
    {topic}

    事实简报：
    {case_brief}

    专家分析：
    {review_text}

    交叉质询：
    {cross_exam}

    结构化评分：
    {scorecard_json}

    请生成最终 Markdown 报告，结构为：
    # 高管摘要
    # 最终建议
    # 决策依据
    # 政策、法律与合规判断
    # 商业、管理与财务测算
    # 软件与 IT 落地方案
    # 风险登记册
    # 量化评分解释
    # 30/60/90 天路线图
    # 董事会需要拍板的事项
    """
    return call_ernie(client, system_prompt, user_prompt, enable_web_search=False)


def build_index(run_dir: Path, topic: str, scorecard: dict[str, Any]) -> str:
    total_score = scorecard.get("total_score", "N/A")
    recommendation = scorecard.get("recommendation", "N/A")
    files = [
        "00_case_brief.md",
        *[expert.output_file for expert in EXPERTS],
        "05_cross_examination.md",
        "06_scorecard.json",
        "final_report.md",
    ]
    file_list = "\n".join(f"- `{name}`" for name in files)
    return dedent(
        f"""
        # ERNIE-5.1 Decision Lab Run

        Topic: {topic}

        Recommendation: `{recommendation}`

        Total score: `{total_score}`

        ## Artifacts

        {file_list}
        """
    ).strip()


def run_pipeline(args: argparse.Namespace) -> Path:
    client = build_client()
    run_dir = create_run_dir(args.output_dir)

    metadata = {
        "topic": args.topic,
        "model": MODEL,
        "base_url": BASE_URL,
        "web_search": not args.no_web_search,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_text(run_dir / "metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))

    started = time.time()
    case_brief = build_case_brief(client, args.topic, not args.no_web_search)
    write_text(run_dir / "00_case_brief.md", case_brief)

    reviews: dict[str, str] = {}
    for expert in EXPERTS:
        review = run_expert_review(client, args.topic, case_brief, expert, not args.no_web_search)
        reviews[expert.key] = review
        write_text(run_dir / expert.output_file, review)

    cross_exam = run_cross_examination(client, args.topic, case_brief, reviews)
    write_text(run_dir / "05_cross_examination.md", cross_exam)

    scorecard = run_scorecard(client, args.topic, case_brief, reviews, cross_exam)
    write_text(run_dir / "06_scorecard.json", json.dumps(scorecard, ensure_ascii=False, indent=2))

    final_report = run_final_report(client, args.topic, case_brief, reviews, cross_exam, scorecard)
    write_text(run_dir / "final_report.md", final_report)

    index = build_index(run_dir, args.topic, scorecard)
    elapsed = round(time.time() - started, 1)
    index += f"\n\nElapsed seconds: `{elapsed}`\n"
    write_text(run_dir / "README.md", index)

    stage_header("Stage 6/6: 完成")
    print(f"输出目录：{run_dir}")
    print(f"最终报告：{run_dir / 'final_report.md'}")
    print(f"评分文件：{run_dir / '06_scorecard.json'}")
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ERNIE-5.1 多角色企业决策分析流水线")
    parser.add_argument("topic", nargs="?", default=DEFAULT_TOPIC, help="要分析的决策议题")
    parser.add_argument(
        "--no-web-search",
        action="store_true",
        help="关闭 AI Studio web_search 联网增强",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="输出目录，默认 reports",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
