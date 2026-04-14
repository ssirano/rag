from flask import Flask, request, render_template, jsonify
import os
import re
from collections import defaultdict

import PyPDF2
import faiss
import numpy as np
import requests
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

embedder = SentenceTransformer("jhgan/ko-sroberta-multitask")
reranker = CrossEncoder("Dongjin-kr/ko-reranker")

chunks = []
index = None
bm25 = None
full_text = ""
chunk_embeddings = None

QUESTION_STOPWORDS = {
    "누구", "무엇", "뭐", "어디", "어느", "언제", "왜", "어떻게", "얼마나",
    "몇", "인가", "이지", "일까", "있나", "있지", "있어", "있나요",
    "알려줘", "말해줘", "설명해줘", "대답", "문서", "내용", "대한",
    "하는", "하는지", "인가요", "입니까", "것", "거", "좀", "는지",
    "이야", "이냐", "은", "는", "이", "가", "을", "를",
}

RELATION_TERMS = {
    "이름", "자는", "자", "호", "출신", "고향", "사람", "아버지", "어머니",
    "아들", "딸", "형제", "의형제", "주군", "부하", "스승", "제자",
    "태수", "왕", "황제", "장수", "군사", "책사", "부인", "아내",
}

JOSA = sorted(
    [
        "에서는", "으로는", "에서의", "에서만", "이라도", "들은",
        "에서", "으로", "까지", "부터", "보다", "처럼", "만큼",
        "에게", "한테", "께서", "이라", "하고", "라고", "이며",
        "이나", "에는", "으면", "지만", "는데", "보다",
        "은", "는", "이", "가", "을", "를", "에", "로", "과", "와", "도", "만",
    ],
    key=len,
    reverse=True,
)


def extract_text(filepath):
    ext = filepath.rsplit(".", 1)[1].lower()
    if ext == "txt":
        for encoding in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
            try:
                with open(filepath, "r", encoding=encoding) as f:
                    return f.read()
            except (UnicodeDecodeError, LookupError):
                continue
        return ""
    if ext == "pdf":
        text = ""
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        return text
    return ""


def normalize_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text):
    text = normalize_text(text)
    if not text:
        return []

    parts = re.split(r"(?<=[\.\?\!。！？])\s+|\n+", text)
    sentences = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        if len(cleaned) > 600:
            for i in range(0, len(cleaned), 300):
                piece = cleaned[i:i + 300].strip()
                if piece:
                    sentences.append(piece)
        else:
            sentences.append(cleaned)
    return sentences


def chunk_text(text, target_chars=320, max_chars=520, overlap_sentences=1):
    sentences = split_sentences(text)
    if not sentences:
        return []

    out = []
    start = 0
    while start < len(sentences):
        end = start
        current_len = 0

        while end < len(sentences):
            sentence_len = len(sentences[end])
            if end > start and current_len >= target_chars and current_len + sentence_len > max_chars:
                break
            current_len += sentence_len + (1 if end > start else 0)
            end += 1
            if current_len >= max_chars:
                break

        piece = " ".join(sentences[start:end]).strip()
        if piece:
            out.append(piece)

        if end >= len(sentences):
            break
        start = max(end - overlap_sentences, start + 1)

    return out 


def strip_josa(token):
    for josa in JOSA:
        if token.endswith(josa) and len(token) > len(josa):
            return token[:-len(josa)]
    return token


def tokenize_korean(text):
    raw_tokens = re.findall(r"[가-힣\u4e00-\u9fff]+|[a-zA-Z0-9]+", text)
    result = []
    for token in raw_tokens:
        if len(token) < 2:
            continue
        result.append(token)
        stripped = strip_josa(token)
        if stripped != token and len(stripped) >= 1:
            result.append(stripped)
    return result


def unique_preserve_order(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def question_profile(question):
    q = question.strip()
    hints = []
    intent = "general"

    if any(word in q for word in ["어디", "어느 지역", "출신", "고향", "어느 고을"]):
        intent = "location"
        hints.extend(["출신", "고향", "사람", "태생", "출생", "군", "현", "주"])
    elif any(word in q for word in ["누구", "누군지", "어떤 인물"]):
        intent = "person"
        hints.extend(["인물", "사람", "이름", "자", "호"])
    elif any(word in q for word in ["언제", "몇 년", "몇월", "며칠", "시기"]):
        intent = "time"
        hints.extend(["때", "당시", "해", "년", "월", "일", "시기"])
    elif any(word in q for word in ["왜", "이유", "원인", "까닭"]):
        intent = "reason"
        hints.extend(["이유", "원인", "까닭", "때문"])
    elif any(word in q for word in ["어떻게", "어떤 방식", "무슨 방법"]):
        intent = "method"
        hints.extend(["방법", "과정", "방식", "행동"])
    elif any(word in q for word in ["몇", "얼마", "몇 번", "몇 명", "몇 개"]):
        intent = "count"
        hints.extend(["수", "명", "개", "번"])

    focus_tokens = []
    for token in tokenize_korean(q):
        if token in QUESTION_STOPWORDS:
            continue
        focus_tokens.append(token)

    entity_tokens = [
        token for token in focus_tokens
        if token not in RELATION_TERMS and len(token) >= 2
    ]
    relation_tokens = [
        token for token in focus_tokens
        if token in RELATION_TERMS or token in hints
    ]

    if not relation_tokens:
        relation_tokens = [token for token in tokenize_korean(" ".join(hints)) if len(token) >= 1]

    primary_entity = entity_tokens[0] if entity_tokens else ""

    return {
        "intent": intent,
        "focus_tokens": unique_preserve_order(focus_tokens),
        "entity_tokens": unique_preserve_order(entity_tokens),
        "relation_tokens": unique_preserve_order(relation_tokens),
        "hint_tokens": unique_preserve_order(tokenize_korean(" ".join(hints))),
        "primary_entity": primary_entity,
    }


def query_variants(question):
    profile = question_profile(question)
    variants = [question.strip()]

    if profile["entity_tokens"]:
        variants.append(" ".join(profile["entity_tokens"][:6]))
    if profile["entity_tokens"] and profile["relation_tokens"]:
        variants.append(" ".join((profile["entity_tokens"] + profile["relation_tokens"])[:8]))

    roots = [strip_josa(token) for token in tokenize_korean(question) if len(strip_josa(token)) >= 2]
    if roots:
        variants.append(" ".join(unique_preserve_order(roots)[:8]))

    return unique_preserve_order([variant for variant in variants if variant])


def normalize_scores(score_dict):
    if not score_dict:
        return {}

    values = np.array(list(score_dict.values()), dtype="float32")
    max_v = float(np.max(values))
    min_v = float(np.min(values))
    if max_v - min_v < 1e-6:
        return {idx: 1.0 for idx in score_dict}

    return {
        idx: float((score - min_v) / (max_v - min_v))
        for idx, score in score_dict.items()
    }


def reciprocal_rank_fusion(rank_lists, k=60):
    fused = defaultdict(float)
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks, start=1):
            fused[int(idx)] += 1.0 / (k + rank)
    return fused


def count_token_hits(text, tokens):
    if not tokens:
        return 0
    text_tokens = set(tokenize_korean(text))
    return sum(1 for token in tokens if token in text_tokens or token in text)


def lexical_overlap_score(text, profile):
    entity_hits = count_token_hits(text, profile["entity_tokens"])
    relation_hits = count_token_hits(text, profile["relation_tokens"] + profile["hint_tokens"])
    return (entity_hits * 3.0) + (relation_hits * 1.2)


def entity_alignment_bonus(text, profile):
    entity_hits = count_token_hits(text, profile["entity_tokens"])
    relation_hits = count_token_hits(text, profile["relation_tokens"])

    if profile["entity_tokens"] and entity_hits == 0:
        return -3.0
    if profile["entity_tokens"] and relation_hits > 0 and entity_hits == 0:
        return -5.0
    if entity_hits > 0 and relation_hits > 0:
        return 3.0
    if entity_hits > 0:
        return 1.2
    return 0.0


def expand_context_indices(base_indices, total_chunks, radius=1, max_chunks=8):
    selected = []
    for idx in base_indices:
        for neighbor in range(max(0, idx - radius), min(total_chunks, idx + radius + 1)):
            if neighbor not in selected:
                selected.append(neighbor)
            if len(selected) >= max_chunks:
                break
        if len(selected) >= max_chunks:
            break
    return sorted(selected)


def sentence_score(sentence, profile):
    score = lexical_overlap_score(sentence, profile) + entity_alignment_bonus(sentence, profile)

    if profile["intent"] == "location" and any(word in sentence for word in ["사람", "출신", "고향", "태생"]):
        score += 1.5
    if profile["intent"] == "time" and re.search(r"\d|당시|그해|그때", sentence):
        score += 1.5
    if profile["intent"] == "count" and re.search(r"\d", sentence):
        score += 1.0
    if profile["relation_tokens"] and any(token in sentence for token in profile["relation_tokens"]):
        score += 1.0
    if profile["primary_entity"] and profile["primary_entity"] in sentence:
        score += 2.0

    return score


def extract_evidence_sentences(selected_indices, question, max_sentences=4):
    profile = question_profile(question)
    candidates = []

    for idx in selected_indices:
        for sentence in split_sentences(chunks[idx]):
            score = sentence_score(sentence, profile)
            if score <= 0:
                continue
            candidates.append((score, idx, sentence))

    ranked = sorted(candidates, key=lambda item: (-item[0], len(item[2])))
    evidence = []
    seen = set()
    for _, _, sentence in ranked:
        normalized = re.sub(r"\s+", " ", sentence)
        if normalized in seen:
            continue
        seen.add(normalized)
        evidence.append(sentence)
        if len(evidence) >= max_sentences:
            break

    return evidence


def filter_ranked_results(ranked_results, profile):
    if not profile["entity_tokens"]:
        return ranked_results

    strong = []
    weak = []
    for idx, chunk_text_value, score in ranked_results:
        if count_token_hits(chunk_text_value, profile["entity_tokens"]) > 0:
            strong.append((idx, chunk_text_value, score))
        else:
            weak.append((idx, chunk_text_value, score))

    return strong + weak


@app.route("/")
def index_page():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    global chunks, index, bm25, full_text, chunk_embeddings

    try:
        if "file" not in request.files:
            return jsonify({"error": "파일이 없습니다"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "파일이 선택되지 않았습니다"}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        full_text = extract_text(filepath)
        chunks = chunk_text(full_text)

        if not chunks:
            return jsonify({"error": "문서에서 텍스트를 추출하지 못했습니다"}), 400

        embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=True)
        chunk_embeddings = np.array(embeddings).astype("float32")

        dimension = chunk_embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(chunk_embeddings)

        tokenized_chunks = [tokenize_korean(chunk) for chunk in chunks]
        bm25 = BM25Okapi(tokenized_chunks)

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            "message": f"{len(chunks)}개 청크 생성 완료 (파일 크기: {len(full_text):,}자)",
            "chunk_count": len(chunks),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/query", methods=["POST"])
def query():
    global chunks, index, bm25, chunk_embeddings

    try:
        if index is None or bm25 is None or chunk_embeddings is None:
            return jsonify({"error": "먼저 파일을 업로드하세요"}), 400

        question = request.json.get("question", "").strip()
        if not question:
            return jsonify({"error": "질문을 입력하세요"}), 400

        profile = question_profile(question)
        variants = query_variants(question)
        candidate_pool = min(80, len(chunks))
        rerank_pool = min(24, len(chunks))
        top_reranked = min(4, len(chunks))

        rank_lists = []
        bm25_signal = defaultdict(float)
        dense_signal = defaultdict(float)

        for variant in variants:
            tokenized_query = tokenize_korean(variant)
            if not tokenized_query:
                continue

            bm25_scores = np.array(bm25.get_scores(tokenized_query), dtype="float32")
            bm25_top_indices = np.argsort(bm25_scores)[-candidate_pool:][::-1]
            rank_lists.append([int(i) for i in bm25_top_indices])

            for idx in bm25_top_indices:
                bm25_signal[int(idx)] = max(bm25_signal[int(idx)], float(bm25_scores[idx]))

        variant_embeddings = embedder.encode(variants, normalize_embeddings=True)
        query_embedding = np.array(embedder.encode([question], normalize_embeddings=True)[0]).astype("float32")
        for q_emb in variant_embeddings:
            scores, faiss_indices = index.search(np.array([q_emb]).astype("float32"), candidate_pool)
            dense_rank = []
            for idx, score in zip(faiss_indices[0], scores[0]):
                if idx < 0:
                    continue
                dense_rank.append(int(idx))
                dense_signal[int(idx)] = max(dense_signal[int(idx)], float(score))
            if dense_rank:
                rank_lists.append(dense_rank)

        fused = reciprocal_rank_fusion(rank_lists)
        if not fused:
            return jsonify({"error": "검색 결과가 없습니다. 질문을 더 구체화해 주세요."}), 400

        fused_norm = normalize_scores(fused)
        bm25_norm = normalize_scores(bm25_signal)
        dense_norm = normalize_scores(dense_signal)

        combined_scores = {}
        for idx in fused.keys():
            combined_scores[idx] = (
                fused_norm.get(idx, 0.0) * 1.0 +
                bm25_norm.get(idx, 0.0) * 1.35 +
                dense_norm.get(idx, 0.0) * 0.85 +
                lexical_overlap_score(chunks[idx], profile) * 0.35 +
                entity_alignment_bonus(chunks[idx], profile)
            )

        candidate_indices = [
            idx for idx, _ in sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)
        ][:rerank_pool]
        candidate_chunks = [(idx, chunks[idx]) for idx in candidate_indices]

        pairs = [[question, chunk_text_value] for _, chunk_text_value in candidate_chunks]
        rerank_scores = reranker.predict(pairs)
        rerank_min = float(np.min(rerank_scores)) if len(rerank_scores) else 0.0
        rerank_max = float(np.max(rerank_scores)) if len(rerank_scores) else 1.0

        ranked_results = []
        for (idx, chunk_text_value), rerank_score in zip(candidate_chunks, rerank_scores):
            if rerank_max - rerank_min < 1e-6:
                rerank_norm = 1.0
            else:
                rerank_norm = float((rerank_score - rerank_min) / (rerank_max - rerank_min))
            final_score = combined_scores[idx] + (rerank_norm * 1.4)
            ranked_results.append((idx, chunk_text_value, final_score))

        ranked_results.sort(key=lambda item: item[2], reverse=True)
        ranked_results = filter_ranked_results(ranked_results, profile)

        base_indices = [idx for idx, _, _ in ranked_results[:top_reranked]]
        selected_indices = expand_context_indices(base_indices, len(chunks), radius=1, max_chunks=8)
        evidence_sentences = extract_evidence_sentences(selected_indices, question, max_sentences=4)

        context_parts = []
        if evidence_sentences:
            context_parts.append("[핵심 근거 문장]\n" + "\n".join(f"- {sentence}" for sentence in evidence_sentences))
        context_parts.append("[문서 발췌]\n" + "\n\n---\n\n".join(chunks[idx] for idx in selected_indices))
        context = "\n\n".join(context_parts)

        prompt = f"""다음은 문서에서 검색한 근거입니다. 규칙만 지켜 답하세요.

[규칙]
- 질문의 대상 인물이나 대상어가 근거 문장에 실제로 등장하는지 먼저 확인하세요.
- 이름이 다른 인물의 정보는 절대 섞지 마세요.
- 문서 근거가 충분하면 1~2문장으로 직접 답하세요.
- 답변 뒤에 "근거: "로 시작하는 줄을 추가하고 근거 문장을 1~2개 그대로 인용하세요.
- 문서에 근거가 없으면 "문서에서 해당 정보를 찾을 수 없습니다"라고만 답하세요.
- 문서에 없는 내용은 추론하지 마세요.

[질문]
{question}

[검색 근거]
{context}

답변:"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:7b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "top_k": 20,
                    "top_p": 0.9,
                    "num_predict": 300,
                },
            },
            timeout=120,
        )

        if response.status_code == 200:
            result = response.json()
            answer = result.get("response", "").strip()
        else:
            answer = evidence_sentences[0] if evidence_sentences else "문서에서 해당 정보를 찾을 수 없습니다"

        return jsonify({
            "answer": answer,
            "context": context,
            "chunk_indices": [int(i) for i in selected_indices],
            "evidence_sentences": evidence_sentences,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
