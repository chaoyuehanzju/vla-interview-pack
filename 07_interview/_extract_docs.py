from __future__ import annotations

import argparse
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from docx import Document
from pypdf import PdfReader
try:
    from pptx import Presentation
except Exception:  # pragma: no cover
    Presentation = None

try:
    import win32com.client  # type: ignore
except Exception:  # pragma: no cover
    win32com = None


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".pptx", ".txt", ".md", ".doc"}


def extract_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(f"\n--- page {index} ---\n{text}")
    return "\n".join(pages).strip()


def extract_docx(path: Path) -> str:
    document = Document(str(path))
    paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_pptx(path: Path) -> str:
    if Presentation is not None:
        presentation = Presentation(str(path))
        slides = []
        for slide_index, slide in enumerate(presentation.slides, start=1):
            parts = [f"--- slide {slide_index} ---"]
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    text = shape.text.strip()
                    if text:
                        parts.append(text)
            notes = getattr(slide, "notes_slide", None)
            if notes is not None:
                for shape in notes.shapes:
                    if hasattr(shape, "text") and shape.text:
                        text = shape.text.strip()
                        if text:
                            parts.append(f"[notes] {text}")
            slides.append("\n".join(parts))
        return "\n\n".join(slides).strip()

    namespace = {
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    }
    slides = []
    with ZipFile(path) as archive:
        slide_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith("ppt/slides/slide") and name.endswith(".xml")
        )
        for slide_index, slide_name in enumerate(slide_names, start=1):
            root = ET.fromstring(archive.read(slide_name))
            texts = []
            for node in root.findall(".//a:t", namespace):
                text = (node.text or "").strip()
                if text:
                    texts.append(text)
            parts = [f"--- slide {slide_index} ---"]
            parts.extend(texts)
            slides.append("\n".join(parts))
    return "\n\n".join(slides).strip()


def extract_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def extract_doc_via_word(path: Path) -> str:
    if win32com is None:
        raise RuntimeError("win32com is not available")

    word = win32com.client.Dispatch("Word.Application")  # type: ignore[attr-defined]
    word.Visible = False
    document = None
    try:
        document = word.Documents.Open(str(path.resolve()))
        return document.Content.Text.strip()
    finally:
        if document is not None:
            document.Close(False)
        word.Quit()


def extract_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".docx":
        return extract_docx(path)
    if suffix == ".pptx":
        return extract_pptx(path)
    if suffix in {".txt", ".md"}:
        return extract_text_file(path)
    if suffix == ".doc":
        return extract_doc_via_word(path)
    raise ValueError(f"Unsupported file type: {path}")


def build_output_path(source: Path, base: Path, output_dir: Path) -> Path:
    try:
        relative = source.relative_to(base)
        return output_dir / relative.with_suffix(relative.suffix + ".txt")
    except ValueError:
        source_text = source.resolve().as_posix().replace(":", "")
        safe_parts = [part for part in source_text.split("/") if part]
        relative = Path(*safe_parts)
        return output_dir / relative.with_suffix(relative.suffix + ".txt")


def iter_input_files(paths: list[Path]) -> tuple[list[Path], Path]:
    files: list[Path] = []
    if len(paths) == 1 and paths[0].is_dir():
        base = paths[0]
    else:
        base = Path.cwd()

    for path in paths:
        if path.is_dir():
            files.extend(sorted(candidate for candidate in path.rglob("*") if candidate.suffix.lower() in SUPPORTED_SUFFIXES))
        elif path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)

    unique_files = sorted(set(files))
    return unique_files, base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Files or directories to extract")
    parser.add_argument("--output-dir", required=True, help="Output directory for extracted text")
    args = parser.parse_args()

    inputs = [Path(item).resolve() for item in args.paths]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files, base = iter_input_files(inputs)
    failures = []
    for source in files:
        try:
            text = extract_path(source)
            destination = build_output_path(source, base, output_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8")
            print(f"OK {source} -> {destination} ({len(text)} chars)")
        except Exception as exc:  # pragma: no cover
            failures.append((source, str(exc)))
            print(f"FAIL {source}: {exc}", file=sys.stderr)

    if failures:
        print("\nFailures:", file=sys.stderr)
        for source, message in failures:
            print(f"- {source}: {message}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
