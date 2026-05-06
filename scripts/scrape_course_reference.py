#!/usr/bin/env python3
"""Extract public course-page reference material for project planning.

This script is intentionally conservative:
* It only reads the public product page supplied by the user.
* It saves a manifest, concise extracted text, and non-contact images for local
  reference.
* It does not scrape paid lessons or bypass authentication.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


DEFAULT_URL = "https://www.zdjszx.com/p/t_pc/goods_pc_detail/goods_detail/course_30qj2axaOzEkfSQgQvR9lX5OSXD"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "resources" / "course_reference" / "zdjszx_embodied_course"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
}


@dataclass
class ImageItem:
    index: int
    src: str
    title: str
    alt: str
    context: str
    saved_as: str | None
    skipped_reason: str | None


def slug_from_url(url: str, index: int) -> str:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower() or ".jpg"
    return f"image_{index:02d}{suffix}"


def fetch_text(url: str) -> str:
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.text


def extract_init_data(page_html: str) -> dict:
    soup = BeautifulSoup(page_html, "html.parser")
    input_tag = soup.find("input", id="initData")
    if input_tag is None:
        raise RuntimeError("Cannot find #initData in the page.")
    raw_value = input_tag.get("value", "")
    return json.loads(html.unescape(raw_value))


def normalize_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_detail(data: dict) -> tuple[str, BeautifulSoup]:
    detail_html = data.get("goods_detail_text") or ""
    soup = BeautifulSoup(detail_html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = normalize_text(soup.get_text("\n"))
    return text, soup


def should_skip_image(img, context: str) -> str | None:
    src = img.get("src") or ""
    width = img.get("width")
    height = img.get("height")
    title = img.get("title") or ""
    contact_keywords = ("扫码", "咨询", "小助理", "微信")
    if any(keyword in context for keyword in contact_keywords):
        return "contact_or_qr_context"
    if any(token in src for token in ("cUf7zV", "cSgvceS")):
        return "contact_qr_url"
    if width and height:
        try:
            if int(float(width)) <= 240 and int(float(height)) <= 240:
                return "small_contact_like_image"
        except ValueError:
            pass
    if "二维码" in title:
        return "qr_title"
    return None


def nearby_context(img) -> str:
    chunks: list[str] = []
    for node in (img.find_previous(["h2", "h3", "p", "li"]), img.find_next(["p", "li"])):
        if node is not None:
            text = normalize_text(node.get_text(" ", strip=True))
            if text:
                chunks.append(text)
    return " / ".join(chunks)[:300]


def download_images(soup: BeautifulSoup, output_dir: Path) -> list[ImageItem]:
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    items: list[ImageItem] = []
    for idx, img in enumerate(soup.find_all("img"), start=1):
        src = img.get("src") or ""
        if not src:
            continue
        if src.startswith("http://"):
            src = "https://" + src[len("http://") :]
        context = nearby_context(img)
        title = img.get("title") or ""
        alt = img.get("alt") or ""
        skip_reason = should_skip_image(img, context)
        saved_as = None
        if skip_reason is None:
            filename = slug_from_url(src, idx)
            target = image_dir / filename
            try:
                response = requests.get(src, headers=HEADERS, timeout=45)
                response.raise_for_status()
                target.write_bytes(response.content)
                saved_as = str(target.relative_to(output_dir))
            except Exception as exc:  # pragma: no cover - network diagnostic
                skip_reason = f"download_failed:{type(exc).__name__}:{exc}"
        items.append(
            ImageItem(
                index=idx,
                src=src,
                title=title,
                alt=alt,
                context=context[:160],
                saved_as=saved_as,
                skipped_reason=skip_reason,
            )
        )
    return items


def section_outline(soup: BeautifulSoup) -> list[dict[str, str]]:
    outline: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    chunks: list[str] = []
    for node in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        text = normalize_text(node.get_text(" ", strip=True))
        if not text:
            continue
        if node.name in {"h1", "h2", "h3"}:
            if current is not None:
                current["text"] = normalize_text("\n".join(chunks))
                outline.append(current)
            current = {"heading": text, "text": ""}
            chunks = []
        elif current is not None:
            chunks.append(text)
    if current is not None:
        current["text"] = normalize_text("\n".join(chunks))
        outline.append(current)
    return outline


def summarize_for_project(data: dict, detail_text: str, outline: list[dict[str, str]]) -> str:
    headings = [item["heading"] for item in outline]
    inferred_modules = [
        "产业与岗位背景",
        "具身智能技术演进",
        "灵巧操作/移动操作基础任务",
        "仿真体系与框架",
        "Diffusion Policy",
        "VLA",
        "VLA + 触觉",
        "VLA + 强化学习",
        "世界模型",
        "大作业/项目化实践",
    ]
    project_actions = [
        "把现有路线从算法列表改成“脑/小脑/感知-策略-执行”结构。",
        "给每个模块补齐“理论卡片 + 官方代码 + 权重推理 + 可视化素材 + 面试讲法”。",
        "新增触觉/力控路线：先做概念与仿真占位，再接入 GelSight/force-torque 数据集或公开论文复现。",
        "新增世界模型路线：从轨迹预测/视频预测 smoke demo 开始，后续对接 OpenPI/GENIE/robot world model 资料。",
        "把大作业改成 3 个可录屏任务：PushT-DP、LIBERO-SmollVLA、UR5e 规划控制闭环。",
    ]
    return "\n".join(
        [
            "# 课程页面参考摘要：具身大脑+小脑算法与实战全栈教程",
            "",
            f"Source: {DEFAULT_URL}",
            "",
            "## 商品信息",
            "",
            f"- 名称: {data.get('goods_name', '')}",
            f"- 简介: {data.get('goods_brief_text', '')}",
            f"- 页面更新时间: {data.get('updated_at', '')}",
            f"- 公开访问量: {data.get('visit_num', '')}",
            "",
            "## 页面结构",
            "",
            *[f"- {heading}" for heading in headings],
            "",
            "## 归纳出的课程模块",
            "",
            *[f"- {item}" for item in inferred_modules],
            "",
            "## 对当前 VLA 项目的优化动作",
            "",
            *[f"- {item}" for item in project_actions],
            "",
            "## 注意",
            "",
            "本目录只用于个人学习和项目规划参考。不要把对方课程图片、长文本或二维码当作本项目原创材料发布。",
            "",
            "## 公开文本关键词",
            "",
            textwrap.shorten(detail_text.replace("\n", " "), width=1200, placeholder=" ..."),
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    page_html = fetch_text(args.url)
    data = extract_init_data(page_html)
    detail_text, detail_soup = extract_detail(data)
    outline = section_outline(detail_soup)
    images = download_images(detail_soup, output_dir)

    (output_dir / "source_url.txt").write_text(args.url + "\n", encoding="utf-8")
    (output_dir / "public_page_text.txt").write_text(detail_text + "\n", encoding="utf-8")
    (output_dir / "course_data_compact.json").write_text(
        json.dumps(
            {
                "url": args.url,
                "goods_name": data.get("goods_name"),
                "goods_brief_text": data.get("goods_brief_text"),
                "updated_at": data.get("updated_at"),
                "visit_num": data.get("visit_num"),
                "resource_id": data.get("resource_id"),
                "headings": [item["heading"] for item in outline],
                "outline": outline,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "image_manifest.json").write_text(
        json.dumps([asdict(item) for item in images], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "course_reference_summary.md").write_text(
        summarize_for_project(data, detail_text, outline),
        encoding="utf-8",
    )

    print(f"Wrote {output_dir}")
    print(f"text_chars={len(detail_text)} sections={len(outline)} images={len(images)}")
    print(f"downloaded_images={sum(1 for item in images if item.saved_as)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
