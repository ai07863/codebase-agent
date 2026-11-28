import logging
from analysis.pr_diff import PRDiff
from analysis.impact import analyze_impact


logger = logging.getLogger("codebase-agent.pr")

_STATUS_ZH = {"added": "新增", "modified": "修改", "deleted": "删除", "renamed": "重命名"}
_RISK_ZH = {"high": "高", "medium": "中", "low": "低", "none": "无"}
_MAX_DIFF_CHARS = 6000
_MAX_FILE_PATCH_CHARS = 1500


def _build_diff_excerpt(diff: PRDiff, max_chars: int = _MAX_DIFF_CHARS) -> str:
    parts: list[str] = []
    remaining = max_chars
    for f in diff.files:
        if remaining <= 120:
            parts.append("...（其余文件 diff 已省略）")
            break
        patch = (f.patch or "").strip()
        if not patch:
            continue
        snippet = patch[: min(_MAX_FILE_PATCH_CHARS, remaining - 80)]
        if len(patch) > len(snippet):
            snippet += "\n... (truncated)"
        block = f"### {f.path} ({f.status}, +{f.additions}/-{f.deletions})\n```diff\n{snippet}\n```"
        parts.append(block)
        remaining -= len(block) + 2
    return "\n\n".join(parts) if parts else "（无代码 diff 片段）"


def _llm_summary(impact: dict, diff: PRDiff, settings) -> str:
    try:
        from openai import OpenAI
        from agent.react_loop import _chat

        files = "\n".join(
            "- {file}（{status}，+{add}/-{dele}，触及函数：{funcs}）".format(
                file=fb["file"],
                status=_STATUS_ZH.get(fb["status"], fb["status"]),
                add=fb["additions"],
                dele=fb["deletions"],
                funcs="、".join(fb["affected_functions"]) or "无",
            )
            for fb in impact["file_breakdown"]
        )
        callers = "\n".join(
            "- {fn} 被这些函数调用：{cs}".format(fn=fn, cs="、".join(cs))
            for fn, cs in impact["impacted_callers"].items()
            if cs
        ) or "无"
        deleted = "、".join(impact.get("deleted_functions") or []) or "无"
        diff_excerpt = _build_diff_excerpt(diff)

        prompt = (
            f"PR 标题：{diff.pr.title}\n"
            f"PR 描述：{(diff.pr.description or '')[:500]}\n\n"
            f"变更文件：\n{files}\n\n"
            f"删除的函数：{deleted}\n"
            f"可能受影响的下游调用：\n{callers}\n\n"
            f"核心代码 Diff 片段：\n{diff_excerpt}\n\n"
            f"系统评估的风险等级：{_RISK_ZH.get(impact['risk_score'], impact['risk_score'])}\n\n"
            "请结合上述真实代码改动用简体中文写一段简明评审总结："
            "1) 实际改了什么核心逻辑；2) 影响哪些模块或下游调用；3) 需要注意的潜在风险或边界问题。"
            "3-6 句话，客观具体，不要凭空编造未出现的代码。"
        )
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        resp = _chat(
            client,
            settings.llm_model,
            [
                {"role": "system", "content": "你是严谨的代码评审助手，基于真实 diff 用简体中文简洁回答。"},
                {"role": "user", "content": prompt},
            ],
            timeout=getattr(settings, "llm_timeout", 60),
            retries=getattr(settings, "llm_retries", 2),
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.warning("PR 总结生成失败：%s", exc)
        return ""


def format_report(diff: PRDiff, impact: dict, summary: str = "") -> dict:
    sections = []
    sections.append(f"# PR #{diff.pr.number}：{diff.pr.title}")
    sections.append("")
    sections.append(f"**仓库：** {diff.pr.owner}/{diff.pr.repo}")
    sections.append(f"**分支：** {diff.pr.base_branch} ← {diff.pr.head_branch}")
    sections.append("")
    if diff.pr.description:
        sections.append(f"> {diff.pr.description}")
        sections.append("")

    sections.append("## AI 总结")
    sections.append(summary or "（未生成 AI 总结，可能是模型不可用）")
    sections.append("")

    sections.append("## 概览")
    sections.append(f"- 变更文件：{impact['total_files']} 个")
    sections.append(f"- 代码增删：+{impact['total_additions']} / -{impact['total_deletions']} 行")
    sections.append(f"- 受影响函数：{len(impact['changed_functions'])} 个")
    sections.append(f"- 风险等级：{_RISK_ZH.get(impact['risk_score'], impact['risk_score'])}")
    sections.append("")

    sections.append("## 变更文件")
    for fb in impact["file_breakdown"]:
        status = _STATUS_ZH.get(fb["status"], fb["status"])
        sections.append(f"### {fb['file']}（{status}）")
        sections.append(f"- 增删：+{fb['additions']} / -{fb['deletions']} 行")
        sections.append(f"- 触及函数：{len(fb['affected_functions'])}/{fb['total_functions_in_file']} 个")
        if fb["affected_functions"]:
            sections.append(f"- 涉及：`{'`、`'.join(fb['affected_functions'])}`")
        sections.append("")

    sections.append("## 影响分析")
    has_callers = any(callers for callers in impact["impacted_callers"].values())
    if has_callers:
        sections.append("以下函数可能受本次改动影响（被其它函数调用）：")
        for func, callers in impact["impacted_callers"].items():
            if callers:
                sections.append(f"- `{func}` 被调用：`{'`、`'.join(callers)}`")
        sections.append("")
    else:
        sections.append("未检测到下游调用。")
        sections.append("")

    sections.append("## 风险评估")
    risk = impact["risk_score"]
    if risk == "high":
        sections.append("**高风险**：改动较大、影响面广，建议重点评审并补充测试。")
    elif risk == "medium":
        sections.append("**中风险**：中等改动，请仔细检查受影响的区域。")
    elif risk == "none":
        sections.append("**无**：没有识别到被修改的函数。")
    else:
        sections.append("**低风险**：改动小、范围可控。")

    return {
        "pr_number": diff.pr.number,
        "title": diff.pr.title,
        "repo": f"{diff.pr.owner}/{diff.pr.repo}",
        "base_branch": diff.pr.base_branch,
        "head_branch": diff.pr.head_branch,
        "risk_score": impact["risk_score"],
        "summary": summary,
        "stats": {
            "files_changed": impact["total_files"],
            "additions": impact["total_additions"],
            "deletions": impact["total_deletions"],
            "functions_affected": len(impact["changed_functions"]),
        },
        "files": impact["file_breakdown"],
        "impacted_callers": impact["impacted_callers"],
        "markdown_report": "\n".join(sections),
    }


def generate_report(diff: PRDiff, repo_path: str, settings=None, base_repo_path: str | None = None) -> dict:
    impact = analyze_impact(diff, repo_path, base_repo_path=base_repo_path)
    summary = _llm_summary(impact, diff, settings) if settings is not None else ""
    return format_report(diff, impact, summary)