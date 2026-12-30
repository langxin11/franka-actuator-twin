"""Build the site directly from the repository's Markdown sources."""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ENTRIES = {
    "src",
    "configs",
    "examples",
    "experiments",
    "tests",
    "scripts",
    "AGENTS.md",
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "mkdocs.yml",
}


def slugify(value: str, separator: str = "-") -> str:
    """Keep Chinese characters, hyphens and underscores in GitHub-style heading IDs."""
    return re.sub(r"[^\w -]", "", value.strip().lower()).replace(" ", separator)


def on_config(config):
    config.setdefault("mdx_configs", {}).setdefault("toc", {})["slugify"] = slugify

    server = os.getenv("GITHUB_SERVER_URL", "").rstrip("/")
    repo = os.getenv("GITHUB_REPOSITORY")
    repo_url = os.getenv("DOCS_REPO_URL") or config.get("repo_url")
    if not repo_url and server and repo:
        repo_url = f"{server}/{repo}"
    if repo_url:
        config["repo_url"] = repo_url.rstrip("/")
        config["repo_name"] = config.get("repo_name") or config["repo_url"].split("/")[-1]

    site_url = os.getenv("DOCS_SITE_URL") or config.get("site_url")
    if not site_url and server == "https://github.com" and repo:
        owner, name = repo.split("/", 1)
        host = f"{owner.lower()}.github.io"
        site_url = f"https://{host}" if name.lower() == host else f"https://{host}/{name}"
    if site_url:
        config["site_url"] = site_url.rstrip("/") + "/"
    return config


def on_files(files, config):
    # Keep the Markdown helpers importable in the default test environment.
    from mkdocs.structure.files import File

    files.append(File.generated(config, "index.md", abs_src_path=str(ROOT / "README.md")))
    return files


# Match code before links. A link itself can contain a code span in its label.
_MARKDOWN = re.compile(
    r"^[ \t]*(?P<fence>(?P<mark>[`~])(?P=mark){2,})[^\n]*\n"
    r".*?(?:^[ \t]*(?P=fence)(?P=mark)*[ \t]*$|\Z)"
    r"|(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
    r"|(?<![!\\])(?P<image>!)?\[(?P<label>[^\[\]\n]*)\]\((?P<target>[^\s()]+)\)",
    re.MULTILINE | re.DOTALL,
)


def rewrite_links(
    markdown: str, src_uri: str, repo_url: str | None = None, branch: str = "main"
) -> str:
    home = src_uri == "index.md"

    def replace(match: re.Match) -> str:
        target = match["target"]
        if not target:
            return match[0]

        label = match["label"]
        path, marker, anchor = target.partition("#")
        if match["image"]:
            if home and path.removeprefix("./").startswith("docs/assets/"):
                path = path.removeprefix("./").removeprefix("docs/")
            anchor = {
                "gh-light-mode-only": "only-light",
                "gh-dark-mode-only": "only-dark",
            }.get(anchor, anchor)
            return f"![{label}]({path}{marker}{anchor})"

        suffix = marker + anchor
        path = path.removeprefix("./")
        if home and path.startswith("docs/") and path.endswith(".md"):
            return f"[{label}]({path.removeprefix('docs/')}{suffix})"
        if not home and path == "../README.md":
            return f"[{label}](index.md{suffix})"

        if not home:
            if not path.startswith("../"):
                return match[0]
            path = path[3:]
        if path.partition("/")[0] not in REPO_ENTRIES:
            return match[0]
        if not repo_url:
            return label if label.startswith("`") and label.endswith("`") else f"`{path}`"
        kind = "tree" if path.endswith("/") or (ROOT / path).is_dir() else "blob"
        return f"[{label}]({repo_url.rstrip('/')}/{kind}/{branch}/{path}{suffix})"

    return _MARKDOWN.sub(replace, markdown)


def on_page_markdown(markdown, page, config, **kwargs):
    branch = os.getenv("DOCS_REPO_BRANCH") or os.getenv("GITHUB_REF_NAME") or "main"
    return rewrite_links(markdown, page.file.src_uri, config.get("repo_url"), branch)


def on_page_content(html, **kwargs):
    # Material replaces the pre with a shadow DOM. Keep scrolling on its parent.
    return re.sub(
        r'<pre class="mermaid">.*?</pre>',
        r'<div class="diagram-scroll" tabindex="0" role="region" aria-label="流程图">\g<0></div>',
        html,
        flags=re.DOTALL,
    )
