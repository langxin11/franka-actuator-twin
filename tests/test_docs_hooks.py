"""Exercise the documentation hooks without installing the docs extra."""

import re
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://example.org/team/twin"


@pytest.fixture
def hooks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import mkdocs_hooks

    return mkdocs_hooks


@pytest.mark.parametrize("repo_url", [None, REPO])
def test_document_links_and_code(hooks, repo_url):
    code = """`[指南](docs/a.md)` and ``[指南](docs/a.md) `x` ``
````md
```
[指南](docs/a.md)
````
  ~~~text
[示例](examples/run.py)
  ~~~
"""
    links = "[指南](docs/a.md#标题) [首页](docs/b.md)"
    assert hooks.rewrite_links(code + links, "index.md", repo_url) == (
        code + "[指南](a.md#标题) [首页](b.md)"
    )
    unchanged = " [节](#标题) [章](b.md#标题) [外链](https://example.org/docs/a.md) ![图](a.svg)"
    assert (
        hooks.rewrite_links(
            "[首页](../README.md) [示例](../README.md#选择示例或实验)" + unchanged,
            "a.md",
            repo_url,
        )
        == "[首页](index.md) [示例](index.md#选择示例或实验)" + unchanged
    )


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("source,prefix", [("index.md", "docs/"), ("results.md", "")])
def test_theme_images(hooks, theme, source, prefix):
    page = SimpleNamespace(file=SimpleNamespace(src_uri=source))
    image = f"![实测]({prefix}assets/plot.png#gh-{theme}-mode-only)"
    code = f"`{image}` and ``{image} `x` ``\n```md\n{image}\n```\n~~~\n{image}\n~~~\n"
    assert hooks.on_page_markdown(code + image, page, {}) == (
        code + f"![实测](assets/plot.png#only-{theme})"
    )
    assert hooks.on_page_markdown("![](./docs/assets/a.svg#part)", page, {}) == (
        "![](assets/a.svg#part)" if source == "index.md" else "![](./docs/assets/a.svg#part)"
    )


def test_local_images(hooks):
    docs = ROOT / "docs"
    images = set()
    for source in [ROOT / "README.md", *docs.rglob("*.md")]:
        uri = "index.md" if source == ROOT / "README.md" else source.relative_to(docs).as_posix()
        markdown = source.read_text(encoding="utf-8")
        for match in hooks._MARKDOWN.finditer(markdown):
            if not match["image"]:
                continue
            target = urlsplit(match["target"])
            if target.scheme or target.netloc:
                continue
            path = (source.parent / unquote(target.path)).resolve()
            assert path.is_file(), f"{source} -> {target.path}"
            rendered = hooks.rewrite_links(match[0], uri)
            link = hooks._MARKDOWN.fullmatch(rendered)["target"]
            assert (docs / uri).parent.joinpath(unquote(urlsplit(link).path)).resolve() == path
            images.add(path)
    figures = {p.resolve() for p in (docs / "assets" / "figures").glob("*.png")}
    assert len(figures) == 9
    assert figures <= images, f"Unreferenced figures: {sorted(p.name for p in figures - images)}"


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("src/franka_twin/cli.py", "blob"),
        ("configs/bare.yaml", "blob"),
        ("examples/step_latency.py", "blob"),
        ("experiments/latency.py", "blob"),
        ("tests/", "tree"),
        ("src/franka_twin/core", "tree"),
        ("AGENTS.md", "blob"),
        ("pyproject.toml", "blob"),
        ("uv.lock", "blob"),
    ],
)
def test_repository_links(hooks, path, kind):
    for page, prefix in [("index.md", ""), ("architecture.md", "../")]:
        link = f"[源码]({prefix}{path})"
        assert hooks.rewrite_links(link, page) == f"`{path}`"
        assert hooks.rewrite_links(link, page, REPO + "/") == f"[源码]({REPO}/{kind}/main/{path})"
    link = f"[`API`](../{path}#L42)"
    assert hooks.rewrite_links(link, "a.md") == "`API`"
    assert (
        hooks.rewrite_links(link, "a.md", REPO, "dev") == f"[`API`]({REPO}/{kind}/dev/{path}#L42)"
    )


def test_configuration(hooks, monkeypatch):
    for var in ("DOCS_REPO_URL", "DOCS_SITE_URL", "DOCS_REPO_BRANCH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "team/twin")
    monkeypatch.setenv("GITHUB_REF_NAME", "release")
    page = SimpleNamespace(file=SimpleNamespace(src_uri="index.md"))
    config = hooks.on_config({"mdx_configs": {}})
    assert config["site_url"] == "https://team.github.io/twin/"
    assert config["repo_name"] == "twin"
    assert hooks.on_page_markdown("[测试](tests/)", page, config) == (
        "[测试](https://github.com/team/twin/tree/release/tests/)"
    )

    monkeypatch.setenv("DOCS_REPO_URL", REPO)
    monkeypatch.setenv("DOCS_SITE_URL", "https://docs.example.org")
    monkeypatch.setenv("DOCS_REPO_BRANCH", "preview")
    config = hooks.on_config({"mdx_configs": {}})
    assert config["site_url"] == "https://docs.example.org/"
    assert hooks.on_page_markdown("[测试](tests/)", page, config) == (
        f"[测试]({REPO}/tree/preview/tests/)"
    )


def test_all_document_anchors(hooks):
    slugify = hooks.on_config({"mdx_configs": {}})["mdx_configs"]["toc"]["slugify"]
    sources = {"index.md": ROOT / "README.md"}
    sources.update({p.name: p for p in (ROOT / "docs").glob("*.md")})
    headings = {}
    links = []
    for name, path in sources.items():
        text = hooks.rewrite_links(path.read_text(encoding="utf-8"), name)
        headings[name] = {slugify(h) for h in re.findall(r"^#{1,6} +(.+)$", text, re.M)}
        for target, anchor in re.findall(r"\]\(([^()/#\s]*)#([^()\s]+)\)", text):
            links.append((name, target or name, anchor))

    assert links
    for source, target, anchor in links:
        assert anchor in headings[target], f"{source} -> {target}#{anchor}"
