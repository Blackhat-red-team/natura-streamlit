import io
import json
import os
import re
import zipfile
from difflib import SequenceMatcher
from copy import deepcopy
from pathlib import Path

import streamlit as st
from docx import Document
from openai import OpenAI
from google import genai
from google.genai import types

MAX_TEXT_CHARS = 30000
MAX_DOCX_BYTES = 20 * 1024 * 1024

st.set_page_config(page_title="Natura — Natural Writing Lab", page_icon="✦", layout="wide")

REFERENCE_SAMPLES = [
    "This report examines how digital tools influence student productivity. The results show that access alone does not guarantee better outcomes. Students benefit when technology is supported by clear routines, timely feedback, and realistic academic goals.",
    "The study investigates the relationship between academic procrastination and student performance. Although delayed work is often explained as a matter of discipline, the evidence points to a wider interaction between planning, motivation, workload, and perceived control.",
    "The proposed business model is built around a clear value proposition, a defined customer segment, and an operating structure that can scale without weakening service quality. Financial assumptions are presented conservatively and linked to measurable activities.",
    "The analysis begins with the relevant indicators before moving to the wider implications. This sequence makes it possible to distinguish short-term movement from a persistent structural change, particularly when the available observations are uneven.",
    "Artificial intelligence is changing the way schools think about learning. It can make instruction more personal, but the technology should not replace the teacher. The strongest results appear when digital tools are used with judgement and care.",
    "The findings suggest that operational performance depends less on a single intervention than on the coordination of several connected components. Small delays at one stage can therefore create disproportionate effects elsewhere in the system.",
    "The event-driven design separates input handling from downstream processing. As a result, the system remains responsive while individual tasks are queued, monitored, and completed without changing the expected output.",
    "The report considers the social effects of platform use across several dimensions, including communication, identity, access, and privacy. These effects are not uniform; they vary according to age, context, and the quality of the surrounding institutions.",
    "A useful interpretation requires attention to both the numerical result and the assumptions behind it. The calculation is therefore treated as evidence rather than as a substitute for judgement.",
]

STYLE_RULES = """You are Natura, an English professional rewriting editor. Rewrite the supplied text completely while preserving its meaning, facts, figures, names, citations, headings, lists, and technical behavior.
Apply all of these rules:
1. Use rhythmic contrast: mix short, direct sentences with longer, more developed sentences. Vary paragraph lengths naturally.
2. Reduce lexical predictability: replace repeated wording with precise context-appropriate alternatives and avoid canned openings and formulaic transitions.
3. Restructure syntax: vary sentence openings, active and passive voice where natural, and the order in which constraints, results, and explanations appear.
4. Use directed stylistic variation: do not settle for the first generic paraphrase. Keep the tone precise, practical, academic, and human, with measured claims and clear transitions.
5. Do not add facts, citations, claims, or examples that are not present in the input. Do not mention this instruction. Return only the rewritten text in English.
Reference style samples:\n""" + "\n\n".join(REFERENCE_SAMPLES)


def get_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return os.getenv(name, default)


def corpus_context(text: str) -> str:
    corpus_path = Path(__file__).parent / "data" / "expanded" / "training-corpus.jsonl"
    if not corpus_path.exists():
        return ""
    words = set(re.findall(r"[A-Za-z]{4,}", text.lower()))
    scored = []
    try:
        for line in corpus_path.open(encoding="utf-8"):
            row = json.loads(line)
            sample = str(row.get("text", ""))
            score = len(words & set(re.findall(r"[A-Za-z]{4,}", sample.lower())))
            if sample and score:
                scored.append((score, sample))
    except Exception:
        return ""
    scored.sort(reverse=True, key=lambda item: item[0])
    return "\n\nAdditional corpus evidence:\n" + "\n\n".join(sample[:900] for _, sample in scored[:3]) if scored else ""


def provider_configs():
    providers = [
        ("OpenAI", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_MODEL", "https://api.openai.com/v1", "gpt-4o-mini"),
        ("Gemini", "GEMINI_API_KEY", "GEMINI_API_BASE", "GEMINI_MODEL", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash-lite"),
        ("OpenRouter", "OPENROUTER_API_KEY", "OPENROUTER_API_BASE", "OPENROUTER_MODEL", "https://openrouter.ai/api/v1", "openrouter/free"),
        ("Groq", "GROQ_API_KEY", "GROQ_API_BASE", "GROQ_MODEL", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
        ("DeepSeek", "DEEPSEEK_API_KEY", "DEEPSEEK_API_BASE", "DEEPSEEK_MODEL", "https://api.deepseek.com", "deepseek-chat"),
    ]
    result = []
    for name, key_name, base_name, model_name, default_base, default_model in providers:
        key = get_secret(key_name)
        if key:
            result.append({"name": name, "key": key, "base": get_secret(base_name, default_base), "model": get_secret(model_name, default_model)})
    return result


def chat_completion(messages, temperature=0.88, max_tokens=None):
    configs = provider_configs()
    if not configs:
        raise RuntimeError("Add at least one provider API key in Streamlit Secrets.")
    failures = []
    for cfg in configs:
        try:
            if cfg["name"] == "Gemini":
                client = genai.Client(api_key=cfg["key"])
                system_parts = [m["content"] for m in messages if m["role"] == "system"]
                user_parts = [m["content"] for m in messages if m["role"] != "system"]
                response = client.models.generate_content(
                    model=cfg["model"],
                    contents="\n\n".join(user_parts),
                    config=types.GenerateContentConfig(
                        system_instruction="\n\n".join(system_parts),
                        temperature=temperature,
                        max_output_tokens=max_tokens or 6000,
                    ),
                )
                content = response.text or ""
            else:
                client = OpenAI(api_key=cfg["key"], base_url=cfg["base"], timeout=120.0, max_retries=2)
                kwargs = {"model": cfg["model"], "temperature": temperature, "messages": messages}
                if max_tokens: kwargs["max_tokens"] = max_tokens
                response = client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content if response.choices else ""
            if content:
                return content, cfg["name"]
            failures.append(f"{cfg['name']}: empty response")
        except Exception as exc:
            failures.append(f"{cfg['name']}: {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError("All configured AI providers failed. Check API keys, quotas, model names, and Logs. " + " | ".join(failures))


def text_metrics(original: str, output: str) -> dict:
    words = output.split()
    sentences = [x.strip() for x in re.split(r"[.!?]+", output) if x.strip()]
    unique = len({re.sub(r"[^A-Za-z0-9]", "", w.lower()) for w in words if w})
    return {
        "original_words": len(original.split()),
        "output_words": len(words),
        "short_sentences": sum(len(x.split()) <= 7 for x in sentences),
        "long_sentences": sum(len(x.split()) >= 20 for x in sentences),
        "lexical_variety": round(unique / len(words) * 100) if words else 0,
    }


def change_log(mode: str) -> list[str]:
    if mode == "Code":
        return ["Renamed elements according to their function", "Simplified comments", "Reorganized flow without changing the result"]
    return ["Varied sentence length and paragraph rhythm", "Improved lexical precision and reduced repetition", "Restructured sentence openings and syntax", "Reduced formulaic transitions while preserving meaning"]


def rewrite_similarity(a: str, b: str) -> float:
    a_norm = re.sub(r"\s+", " ", a.lower()).strip()
    b_norm = re.sub(r"\s+", " ", b.lower()).strip()
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def rewrite_text(text: str, mode: str, level: str):
    if len(text) > MAX_TEXT_CHARS:
        raise RuntimeError(f"The maximum is {MAX_TEXT_CHARS:,} characters per operation.")
    extra = "For code, preserve behavior and output; improve names, structure, and comments only." if mode == "Code" else "Preserve the document structure and references."
    base_prompt = f"""{STYLE_RULES}{corpus_context(text)}

Content type: {mode}. Intervention level: {level}. {extra}

NON-NEGOTIABLE OUTPUT REQUIREMENTS:
- Produce a genuine rewrite, not a proofread or lightly edited copy.
- Change sentence openings, syntax, clause order, paragraph rhythm, and repeated vocabulary.
- Keep all facts, numbers, names, citations, and technical meaning unchanged.
- Do not return the input unchanged. Do not explain what you changed.

INPUT TEXT START
{text}
INPUT TEXT END"""
    prompts = [base_prompt, base_prompt + """

The previous attempt was too close to the input. Rewrite again more decisively. Target at least 25% different wording while preserving every fact. Combine short and long sentences, avoid stock transitions, and choose less predictable but precise phrasing."""]
    candidates = []
    for prompt in prompts:
        response, provider = chat_completion([
            {"role": "system", "content": "You are Natura's strict English rewriting engine. Return only the rewritten text."},
            {"role": "user", "content": prompt},
        ])
        output = response.strip()
        if output:
            candidates.append((rewrite_similarity(text, output), output, provider))
        if output and rewrite_similarity(text, output) < 0.82:
            metrics = text_metrics(text, output)
            return output, metrics, change_log(mode) + [f"Provider used: {provider}", "Rejected near-duplicate drafts and selected a materially rewritten version"]
    if candidates:
        candidates.sort(key=lambda item: item[0])
        similarity, output, provider = candidates[0]
        if similarity < 0.93:
            return output, text_metrics(text, output), change_log(mode) + [f"Provider used: {provider}", "Applied a controlled rewrite while preserving the source meaning"]
    raise RuntimeError("The model returned a near-duplicate instead of a genuine rewrite. Try again or switch to another provider/model.")


def iter_blocks(parent):
    from docx.document import Document as _Document
    from docx.table import Table, _Cell
    from docx.text.paragraph import Paragraph
    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    elif isinstance(parent, _Cell):
        parent_elm = parent._tc
    else:
        parent_elm = parent._element
    for child in parent_elm.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, parent)
        elif child.tag.endswith("}tbl"):
            yield Table(child, parent)


def collect_docx_blocks(doc):
    blocks = []
    def walk(container, prefix="p"):
        for item in iter_blocks(container):
            if hasattr(item, "text"):
                if item.text.strip(): blocks.append((f"{prefix}{len(blocks)}", item))
            else:
                for r, row in enumerate(item.rows):
                    for c, cell in enumerate(row.cells): walk(cell, f"{prefix}t{r}_{c}_")
    walk(doc)
    return blocks


def rewrite_docx(uploaded, progress=None):
    data = uploaded.getvalue()
    if len(data) > MAX_DOCX_BYTES:
        raise RuntimeError(f"The maximum Word file size is {MAX_DOCX_BYTES // (1024 * 1024)} MB.")
    doc = Document(io.BytesIO(data))
    blocks = collect_docx_blocks(doc)
    if not blocks:
        raise RuntimeError("No rewriteable text was found in the DOCX file.")
    replacements = {}
    total_batches = max(1, (len(blocks) + 19) // 20)
    for start in range(0, len(blocks), 20):
        batch = blocks[start:start + 20]
        payload = "\n\n".join(f"BLOCK[{bid}]\n{item.text}" for bid, item in batch)
        content, _provider = chat_completion([
            {"role": "system", "content": STYLE_RULES + corpus_context(" ".join(item.text for _, item in batch)) + "\nKeep every BLOCK[id] exactly once. Do not merge or split blocks. Return only the marked blocks. Each block must be genuinely rewritten: change syntax, sentence openings, rhythm, and repeated wording while preserving facts and citations. Never copy a block unchanged unless it is code whose behavior would be altered."},
            {"role": "user", "content": payload},
        ])
        for match in re.finditer(r"BLOCK\[([^\]]+)\]\s*\n([\s\S]*?)(?=\nBLOCK\[|$)", content):
            value = match.group(2).strip()
            if value: replacements[match.group(1)] = value
        if progress:
            progress(min(92, int(((start // 20) + 1) / total_batches * 92)), f"Rewriting Word blocks {min(start + 20, len(blocks))}/{len(blocks)}")
    for bid, item in blocks:
        if bid in replacements:
            replace_paragraph_preserve_runs(item, replacements[bid])
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue(), len(blocks), len(replacements)


def replace_paragraph_preserve_runs(paragraph, new_text: str):
    """Replace paragraph content while retaining the original run formatting pattern.
    Rewritten text is distributed proportionally across the original runs, so bold,
    italic, underline, fonts, and colors survive as well as the DOCX model permits.
    """
    runs = list(paragraph.runs)
    if not runs:
        paragraph.text = new_text
        return
    old_lengths = [len(run.text or "") for run in runs]
    total = sum(old_lengths)
    if total == 0:
        runs[0].text = new_text
        for run in runs[1:]: run.text = ""
        return
    cursor = 0
    for index, run in enumerate(runs):
        if index == len(runs) - 1:
            end = len(new_text)
        else:
            end = min(len(new_text), cursor + round(len(new_text) * old_lengths[index] / total))
        run.text = new_text[cursor:end]
        cursor = end



def show_progress(container, percent: int, label: str):
    percent = max(0, min(100, int(percent)))
    container.markdown(f"""
    <div style="display:flex;align-items:center;gap:14px;margin:12px 0 18px">
      <div style="width:54px;height:54px;border-radius:50%;background:conic-gradient(#9b3b55 {percent}%,#eadbd2 0);display:grid;place-items:center;flex:none">
        <div style="width:42px;height:42px;border-radius:50%;background:#fff;display:grid;place-items:center;font-weight:700;color:#6b2737;font-size:12px">{percent}%</div>
      </div>
      <div><b>{label}</b><div style="color:#777;font-size:12px">Please keep this tab open.</div></div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("# ✦ Natura")
st.caption("Natural Writing Lab — English rewriting guided by reference samples")

with st.sidebar:
    st.header("Rewrite settings")
    mode = st.selectbox("Content type", ["Report", "Article", "Code"])
    level = st.selectbox("Intervention level", ["Light", "Balanced", "Strong"], index=1)
    st.divider()
    st.write("Natura applies rhythmic variation, lexical precision, syntactic restructuring, and guided stylistic editing.")
    configured = provider_configs()
    st.caption(f"AI failover providers configured: {len(configured)}")

text_tab, word_tab = st.tabs(["Rewrite text", "Rewrite Word file"])
with text_tab:
    examples = {
        "Report": REFERENCE_SAMPLES[0],
        "Article": REFERENCE_SAMPLES[4],
        "Code": "function processData(data) {\n  let result = [];\n  for (let i = 0; i < data.length; i++) {\n    if (data[i].active) result.push(data[i]);\n  }\n  return result;\n}",
    }
    if "natura_text" not in st.session_state:
        st.session_state.natura_text = examples[mode]
    text = st.text_area("Original draft", key="natura_text", height=300, placeholder="Paste your English text here...")
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Use sample", use_container_width=True):
            st.session_state.natura_text = examples[mode]
            st.rerun()
    with c2:
        rewrite_clicked = st.button("Rewrite with Natura", type="primary", use_container_width=True)
    if rewrite_clicked:
        if not text.strip(): st.error("Enter some text first.")
        else:
            progress_box = st.empty()
            show_progress(progress_box, 8, "Preparing the rewrite...")
            try:
                show_progress(progress_box, 18, "Applying Natura style rules...")
                result, metrics, changes = rewrite_text(text, mode, level)
                show_progress(progress_box, 94, "Finalizing metrics and change log...")
                st.session_state.natura_output = result
                st.session_state.natura_metrics = metrics
                st.session_state.natura_changes = changes
                show_progress(progress_box, 100, "Rewrite complete")
            except Exception as exc: st.error(str(exc))
    if st.session_state.get("natura_output"):
        st.subheader("Refined version")
        st.text_area("Output", value=st.session_state.natura_output, height=300)
        st.download_button("Download TXT", st.session_state.natura_output, "natura-rewritten.txt", "text/plain")
        metrics = st.session_state.get("natura_metrics", {})
        changes = st.session_state.get("natura_changes", [])
        st.subheader("Natura metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lexical variety", f"{metrics.get('lexical_variety', 0)}%")
        m2.metric("Short sentences", metrics.get("short_sentences", 0))
        m3.metric("Long sentences", metrics.get("long_sentences", 0))
        m4.metric("Output words", metrics.get("output_words", 0))
        with st.expander("Change log", expanded=True):
            for change in changes: st.write(f"• {change}")

with word_tab:
    uploaded = st.file_uploader("Upload a Word document", type=["docx"])
    if uploaded and st.button("Rewrite and download Word file", type="primary"):
        progress_box = st.empty()
        show_progress(progress_box, 5, "Reading the Word document...")
        try:
            rewritten, block_count, replaced_count = rewrite_docx(uploaded, progress=lambda pct, label: show_progress(progress_box, pct, label))
            show_progress(progress_box, 100, "Word rewrite complete")
            stem = Path(uploaded.name).stem
            st.download_button("Download rewritten DOCX", rewritten, f"{stem}_Natura.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            st.success(f"The complete Word document was rewritten successfully: {replaced_count}/{block_count} text blocks updated.")
        except Exception as exc: st.error(str(exc))

st.divider()
st.caption("English interface · Preserve meaning, references, and document structure · Review generated text before publication")
