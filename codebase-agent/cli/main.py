import subprocess
import sys
from pathlib import Path
import click
from rich.console import Console
from rich.markdown import Markdown
from config.settings import Settings
from code_parser.ast_parser import parse_repo
from code_parser.repo_cache import parse_repo_cached
from code_parser.relationship import build_call_graph
from embedding.embedder import Embedder
from retrieval.vector_store import VectorStore
from retrieval.ast_index import ASTIndex
from agent.react_loop import process_query
from web.validation import (
    RepoValidationError, origin_matches, parse_repo_url, read_origin, repo_path, validate_ref,
)


console = Console()


@click.group()
def cli():
    pass


@cli.command()
@click.argument("repo_url")
@click.option("--branch", default=None, help="指定克隆的分支")
def analyze(repo_url: str, branch: str | None):
    """克隆仓库并分析代码库"""
    settings = Settings.load()
    repos_dir = Path(settings.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    try:
        repo_name = parse_repo_url(repo_url)
        target = repo_path(repos_dir, repo_name)
        branch = validate_ref(branch)
    except RepoValidationError as exc:
        console.print(f"[red]{exc}[/]")
        sys.exit(1)

    if target.exists():
        existing = read_origin(target)
        if existing is None:
            console.print(f"[red]仓库已存在但无法读取 origin：{target}，请先删除[/]")
            sys.exit(1)
        if not origin_matches(existing, repo_url):
            console.print(
                f"[red]仓库目录 {target.name} 已属于 {existing}，拒绝将其复用于 {repo_url}；请先删除该目录或使用不同仓库名[/]"
            )
            sys.exit(1)
        console.print(f"[yellow]仓库已存在 {target}，跳过克隆[/]")
    else:
        console.print(f"[green]正在克隆 {repo_url}...[/]")
        cmd = ["git", "clone", "--depth", "1"]
        if branch:
            cmd.extend(["--branch", branch])
        cmd.extend(["--", repo_url, str(target)])
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            console.print(f"[red]克隆失败: {result.stderr}[/]")
            sys.exit(1)

    console.print("[green]正在使用 AST 解析代码...[/]")
    nodes = parse_repo_cached(str(target), settings.repo_cache_dir)
    console.print(f"[green]找到 {len(nodes)} 个函数/类[/]")

    console.print("[green]正在构建搜索索引...[/]")
    embedder = Embedder(settings.embedding_model)
    vector_store = VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir)
    vector_store.add(nodes, embedder)
    ast_index = ASTIndex(nodes)

    console.print("\n[bold cyan]CodeBase Agent 已就绪！可以开始提问了[/]")
    console.print("[dim]输入 'exit' 退出，'graph' 查看调用关系图[/]\n")

    while True:
        try:
            query = console.input("[bold]Q> [/]")
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("exit", "quit"):
            break
        if query.lower() == "graph":
            graph = build_call_graph(nodes)
            for caller, callees in graph.items():
                if callees:
                    console.print(f"[blue]{caller}[/] -> {', '.join(callees)}")
            continue
        if not query.strip():
            continue

        with console.status("[cyan]思考中...[/]"):
            answer = process_query(query, str(target), vector_store, ast_index, embedder, settings)
        console.print(Markdown(answer))
        console.print()


if __name__ == "__main__":
    cli()