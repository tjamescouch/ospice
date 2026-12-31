"""Automated verification of OWL specification compliance (/Users/jamescouch/dev/owl/SPEC.md),
Thoughtscape umbrella naming, TeX-above-SEL markdown formatting, and compiled .sel kernel parity.
"""
from __future__ import annotations

import pathlib
import re

import pytest

import live
import ospice

ROOT = pathlib.Path(ospice.HERE)
OWL_DIR = ROOT / "owl"
ALL_MD = sorted([
    ROOT / "README.md",
    *ROOT.glob("owl/**/*.md"),
    *ROOT.glob("docs/**/*.md"),
    *ROOT.glob("examples/**/*.md"),
])
VALID_TAGS = {"unclear", "not-implemented", "partial", "deprecated"}
SECTION_RULES = {
    "product": {"components", "behaviors", "constraints"},
    "component": {"state", "capabilities", "interfaces", "invariants"},
    "behavior": {"flow", "failure modes"},
}
# Macros GitHub's MathJax renderer rejects inside ```math blocks
GITHUB_REFUSED_TEX = re.compile(
    r"\\(operatorname|newcommand|renewcommand|def|let|require|href|includegraphics|style|class|cssId|unicode|bbox)(?![A-Za-z])"
)
BAD_THOUGHTSCAPE = re.compile(
    r"\b(omnicompile|thought[\s-]+scape|thotscape|totscape|taughtscape)\b",
    re.I,
)


def _strip_fences(lines: list[str]) -> list[tuple[int, str]]:
    """Return (lineno, line) pairs outside fenced code blocks."""
    out, in_fence = [], False
    for idx, raw in enumerate(lines, 1):
        if raw.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, raw))
    return out


def check_tex_above_sel(text: str, label: str = "<md>") -> tuple[int, list[str]]:
    """Verify every ```sel block has a non-empty ```math block directly above it (no prose between)
    and no ```math block uses GitHub-refused TeX macros.
    """
    errors: list[str] = []
    sel_count = 0
    in_fence: str | None = None
    fence_body: list[str] = []
    last_closed_fence: str | None = None
    last_closed_nonempty = False
    saw_prose_since_fence = False

    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if in_fence is None:
            if stripped.startswith("```"):
                lang = stripped[3:].strip()
                if lang == "sel":
                    sel_count += 1
                    if last_closed_fence != "math" or not last_closed_nonempty or saw_prose_since_fence:
                        errors.append(f"{label}:{lineno}: ```sel block must have a non-empty ```math block directly above it")
                in_fence = lang or "plain"
                fence_body = []
            elif stripped:
                saw_prose_since_fence = True
        else:
            if stripped == "```":
                if in_fence == "math":
                    for body_ln in fence_body:
                        if GITHUB_REFUSED_TEX.search(body_ln):
                            errors.append(f"{label}:{lineno}: GitHub-refused TeX macro in ```math: {body_ln.strip()}")
                last_closed_fence = in_fence
                last_closed_nonempty = any(ln.strip() for ln in fence_body)
                in_fence = None
                fence_body = []
                saw_prose_since_fence = False
            else:
                fence_body.append(raw)

    if in_fence is not None:
        errors.append(f"{label}: unclosed ```{in_fence} code fence")
    return sel_count, errors


def test_owl_files_follow_spec_structure_and_zero_orphans():
    owl_files = sorted(OWL_DIR.rglob("*.md"))
    product = OWL_DIR / "product.md"
    assert product in owl_files, "owl/product.md is required"

    linked_from_product: set[pathlib.Path] = set()
    for target in re.findall(r"\[[^\]]+\]\(([^)#]+)\)", product.read_text(encoding="utf-8")):
        if not target.startswith(("http://", "https://")):
            resolved = (product.parent / target).resolve()
            assert resolved.exists(), f"owl/product.md links to missing file {target!r}"
            linked_from_product.add(resolved)

    # Every file in owl/ other than product.md must be linked from product.md (0 orphans)
    orphans = {p.resolve() for p in owl_files if p != product} - linked_from_product
    assert not orphans, f"orphan owl files not linked from product.md: {sorted(str(p.relative_to(ROOT)) for p in orphans)}"

    for path in owl_files:
        rel = path.relative_to(OWL_DIR)
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*\.md", path.name), f"{rel}: filename must be lowercase hyphenated"

        lines = path.read_text(encoding="utf-8").splitlines()
        prose = _strip_fences(lines)
        assert prose, f"{rel}: empty file"

        # 1. Title heading `# lowercase-name`
        _, first_line = prose[0]
        expected_title = "# ospice" if path == product else f"# {path.stem}"
        assert first_line.strip() == expected_title, f"{rel}: expected first line {expected_title!r}, got {first_line!r}"

        # 2. Single-sentence lead summary before first `##` section
        lead_lines: list[str] = []
        sections: list[tuple[int, str]] = []
        seen_h2 = False
        for lineno, raw in prose[1:]:
            s = raw.strip()
            if s.startswith("## "):
                seen_h2 = True
                sections.append((lineno, s[3:].strip()))
            elif not seen_h2 and s:
                lead_lines.append(s)

        assert len(lead_lines) == 1, f"{rel}: expected one-sentence lead summary after {expected_title!r}, got {lead_lines!r}"
        lead = lead_lines[0]
        assert lead.endswith("."), f"{rel}: lead summary must end with a period: {lead!r}"
        # Strip inline code and URLs before checking sentence count
        plain_lead = re.sub(r"`[^`]*`|\([^)]*\)", "", lead)
        assert len([seg for seg in re.split(r"\.\s+", plain_lead) if seg.strip()]) == 1, f"{rel}: lead summary must be a single sentence: {lead!r}"

        # 3. Valid `##` sections per file role
        role = (
            "product" if path == product
            else "constraints" if path.name == "constraints.md"
            else "component" if rel.parts[0] == "components"
            else "behavior" if rel.parts[0] == "behaviors"
            else "unknown"
        )
        assert role != "unknown", f"{rel}: unexpected directory in owl/"
        assert sections, f"{rel}: must contain at least one ## section"
        if role in SECTION_RULES:
            bad_secs = [sec for _, sec in sections if sec not in SECTION_RULES[role]]
            assert not bad_secs, f"{rel}: invalid sections {bad_secs!r} for {role} (allowed: {sorted(SECTION_RULES[role])})"
        if role == "behavior" and any(sec == "flow" for _, sec in sections):
            # Behavior flow steps must be numbered 1., 2., ...
            numbered = [raw for _, raw in prose if re.match(r"^\d+\.\s+\S", raw.strip())]
            assert len(numbered) >= 3, f"{rel}: ## flow must contain numbered steps"

        # 4. Internal relative links resolve
        for _, raw in prose:
            for target in re.findall(r"\[[^\]]+\]\(([^)#]+)\)", raw):
                if not target.startswith(("http://", "https://")):
                    assert (path.parent / target).resolve().exists(), f"{rel}: broken link {target!r}"

        # 5. Status tags follow [tag: reason]
        for lineno, raw in prose:
            cleaned = re.sub(r"`[^`]*`", "", raw)
            cleaned = re.sub(r"\[[^\]]+\]\([^)]+\)", "", cleaned)
            for bracket in re.findall(r"\[([^\[\]]+)\]", cleaned):
                tag, sep, reason = bracket.partition(":")
                assert sep == ":" and tag.strip() in VALID_TAGS and reason.strip(), (
                    f"{rel}:{lineno}: invalid OWL tag [{bracket}] (expected one of {sorted(VALID_TAGS)} with ': reason')"
                )


def test_thoughtscape_umbrella_naming():
    for required in (ROOT / "README.md", OWL_DIR / "product.md", OWL_DIR / "constraints.md"):
        text = required.read_text(encoding="utf-8")
        assert "Thoughtscape" in text and "https://github.com/tjamescouch/thoughtscape" in text, (
            f"{required.relative_to(ROOT)} must reference Thoughtscape (https://github.com/tjamescouch/thoughtscape)"
        )
    for md in ALL_MD:
        text = md.read_text(encoding="utf-8")
        m = BAD_THOUGHTSCAPE.search(text)
        assert m is None, f"{md.relative_to(ROOT)} contains forbidden/stale umbrella name {m.group(0)!r}"


def test_every_markdown_sel_block_has_tex_directly_above_it():
    total_sel = 0
    all_errors: list[str] = []
    for md in ALL_MD:
        cnt, errs = check_tex_above_sel(md.read_text(encoding="utf-8"), str(md.relative_to(ROOT)))
        total_sel += cnt
        all_errors.extend(errs)
    assert not all_errors, "\n".join(all_errors)
    assert total_sel >= 9, f"expected >= 9 TeX-above-SEL pairs across README.md and owl/**, found {total_sel}"


def test_tex_above_sel_checker_catches_violations():
    assert check_tex_above_sel("```math\nf(x) = x^2\n```\n\n```sel\nf(x) = x^2\n```\n")[1] == []
    assert check_tex_above_sel("```sel\nf(x) = x^2\n```\n")[1]
    assert check_tex_above_sel("```math\nf(x) = x^2\n```\nProse in between.\n```sel\nf(x) = x^2\n```\n")[1]
    assert check_tex_above_sel("```math\n\n```\n```sel\nf(x) = x^2\n```\n")[1]
    assert check_tex_above_sel("```math\n\\operatorname{lim\\_exp}(u)\n```\n```sel\nlim_exp(u) = u\n```\n")[1]


def test_compiled_sel_device_artifacts_export_every_bundle():
    js_text = (ROOT / "viewer" / "devices.sel.mjs").read_text(encoding="utf-8")
    wgsl_text = (ROOT / "viewer" / "devices.wgsl.mjs").read_text(encoding="utf-8")
    for fname, _ in live.DEVICE_SPECS:
        assert f"export function {fname}(" in js_text, f"viewer/devices.sel.mjs missing {fname}"
        assert f"fn {fname}(" in wgsl_text, f"viewer/devices.wgsl.mjs missing {fname}"
    sel_text = (ROOT / "sel" / "devices.sel").read_text(encoding="utf-8")
    for members in ospice.BUNDLES.values():
        for member in members:
            assert re.search(rf"^{re.escape(member)}\s*\(", sel_text, flags=re.M), f"sel/devices.sel missing {member}"
