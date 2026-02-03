import importlib.util
import os
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import whisper
from PIL import Image
from scenedetect import ContentDetector, detect
from sentence_transformers import SentenceTransformer

# -----------------------------
# Config
# -----------------------------
DB_NAME = "project_arc_final.db"
SCENE_THRESHOLD = 27.0
TMP_DIR = "_arc_tmp"

VISION_MODEL_NAME = "gemini-1.5-flash"
EMBED_MODEL_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"
WHISPER_MODEL_NAME = "base"
GEMINI_API_KEY_ENV = "ARC_GEMINI_API_KEY"
LOCAL_VISION_MODEL_NAME = "Salesforce/blip-image-captioning-base"
HF_TOKEN_ENV = "HF_TOKEN"
HF_ENDPOINT_ENV = "HF_ENDPOINT"
HF_HOME_ENV = "HF_HOME"


# -----------------------------
# Model cache (성능)
# -----------------------------
_EMBED_MODEL: Optional[SentenceTransformer] = None


def get_embed_model() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBED_MODEL


# -----------------------------
# DB Layer (FTS5 + 동기화 트리거)
# -----------------------------
def init_db(db_name: str = DB_NAME) -> sqlite3.Connection:
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()

    # 기본 테이블 (추적 메타 추가: dtype/model)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS scenes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_name TEXT NOT NULL,
            start_time REAL NOT NULL,
            end_time REAL NOT NULL,

            transcript TEXT,
            vision_summary TEXT,
            tags TEXT,

            embedding BLOB,
            embedding_dim INTEGER,
            embedding_dtype TEXT,
            embed_model TEXT,
            vision_model TEXT,

            created_at TIMESTAMP
        )
    """
    )

    # 인덱스
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_video_time ON scenes(video_name, start_time, end_time);"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tags ON scenes(tags);")

    # FTS5 가상 테이블 (content 연동)
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS scenes_fts
        USING fts5(transcript, vision_summary, tags, content='scenes', content_rowid='id')
    """
    )

    # INSERT 트리거
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS scenes_ai AFTER INSERT ON scenes BEGIN
          INSERT INTO scenes_fts(rowid, transcript, vision_summary, tags)
          VALUES (new.id, new.transcript, new.vision_summary, new.tags);
        END;
    """
    )

    # UPDATE 트리거 (기존 row 갱신)
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS scenes_au AFTER UPDATE ON scenes BEGIN
          INSERT INTO scenes_fts(scenes_fts, rowid, transcript, vision_summary, tags)
          VALUES('delete', old.id, old.transcript, old.vision_summary, old.tags);
          INSERT INTO scenes_fts(rowid, transcript, vision_summary, tags)
          VALUES (new.id, new.transcript, new.vision_summary, new.tags);
        END;
    """
    )

    # DELETE 트리거
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS scenes_ad AFTER DELETE ON scenes BEGIN
          INSERT INTO scenes_fts(scenes_fts, rowid, transcript, vision_summary, tags)
          VALUES('delete', old.id, old.transcript, old.vision_summary, old.tags);
        END;
    """
    )

    conn.commit()
    return conn


# -----------------------------
# Vision client + parsing
# -----------------------------
class VisionAnalyzer:
    def analyze(self, image_path: str) -> Tuple[str, List[str], Optional[str]]:
        raise NotImplementedError


class GeminiVisionAnalyzer(VisionAnalyzer):
    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise RuntimeError(f"{GEMINI_API_KEY_ENV} 환경변수를 설정해주세요.")
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self._client = genai.GenerativeModel(model_name)

    def analyze(self, image_path: str) -> Tuple[str, List[str], Optional[str]]:
        try:
            with Image.open(image_path) as img:
                prompt = (
                    "장면을 분석해 주세요.\n"
                    "1) 장소/행동/분위기를 한국어 1문장으로 요약\n"
                    "2) 핵심 키워드 3개를 '키워드: A, B, C' 형식으로 출력\n"
                )
                resp = self._client.generate_content([prompt, img])
            summary, tags = parse_vision_response(resp.text or "")
            return summary, tags, None
        except Exception as exc:
            return "", [], str(exc)


class LocalVisionAnalyzer(VisionAnalyzer):
    def __init__(self, model_name: str, *, use_auth_token: Optional[str], local_files_only: bool):
        if importlib.util.find_spec("transformers") is None:
            raise RuntimeError("transformers 패키지가 필요합니다. `pip install transformers`")
        from transformers import pipeline

        self._pipeline = pipeline(
            "image-to-text",
            model=model_name,
            use_auth_token=use_auth_token,
            local_files_only=local_files_only,
        )

    def analyze(self, image_path: str) -> Tuple[str, List[str], Optional[str]]:
        try:
            with Image.open(image_path) as img:
                result = self._pipeline(img, max_new_tokens=64)
            if not result:
                return "", [], "로컬 비전 모델 결과가 비어 있습니다."
            caption = (result[0].get("generated_text") or "").strip()
            summary = caption
            tags = keywords_from_caption(caption)
            return summary, tags, None
        except Exception as exc:
            return "", [], str(exc)


class NullVisionAnalyzer(VisionAnalyzer):
    def analyze(self, image_path: str) -> Tuple[str, List[str], Optional[str]]:
        return "", [], "vision disabled"


def build_vision_analyzer(
    backend: str,
    model_name: str = VISION_MODEL_NAME,
    local_model_name: str = LOCAL_VISION_MODEL_NAME,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
) -> VisionAnalyzer:
    if backend == "gemini":
        api_key = os.getenv(GEMINI_API_KEY_ENV, "").strip()
        return GeminiVisionAnalyzer(api_key=api_key, model_name=model_name)
    if backend == "local":
        return LocalVisionAnalyzer(
            model_name=local_model_name,
            use_auth_token=hf_token,
            local_files_only=local_files_only,
        )
    if backend == "none":
        return NullVisionAnalyzer()
    raise ValueError(f"알 수 없는 vision backend: {backend}")


def parse_vision_response(text: str) -> Tuple[str, List[str]]:
    """요약 1문장 + 키워드 3개를 흔들리는 출력에서도 최대한 복원"""
    cleaned = (text or "").strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    joined = " ".join(lines)

    # 요약/키워드 패턴 우선
    summary_match = re.search(r"요약\s*[:\-]\s*(.+?)(?=키워드\s*[:\-]|$)", joined)
    keyword_match = re.search(r"키워드\s*[:\-]\s*(.+)$", joined)

    summary = summary_match.group(1).strip() if summary_match else (lines[0] if lines else "")
    keyword_line = keyword_match.group(1).strip() if keyword_match else ""

    if not keyword_line:
        # 콤마 포함 라인을 찾아본다
        for line in lines:
            if "," in line:
                keyword_line = line
                break
    if not keyword_line:
        keyword_line = joined

    keyword_line = re.sub(r"키워드\s*[:\-]\s*", "", keyword_line)
    parts = [part.strip() for part in re.split(r"[,/;]", keyword_line) if part.strip()]

    tags = []
    for part in parts:
        if part not in tags:
            tags.append(part)
        if len(tags) >= 3:
            break

    return summary, tags


def keywords_from_caption(text: str) -> List[str]:
    words = re.findall(r"[A-Za-z가-힣0-9]+", text.lower())
    tags = []
    for word in words:
        if word not in tags:
            tags.append(word)
        if len(tags) >= 3:
            break
    return tags


# -----------------------------
# Video utilities
# -----------------------------
def safe_video_duration(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps <= 0 or frames <= 0:
        return 0.0
    return float(frames / fps)


def extract_keyframe_with_cap(cap: cv2.VideoCapture, t_sec: float, out_path: str) -> bool:
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return False
    return cv2.imwrite(out_path, frame)


def transcribe_whisper(stt_model, video_path: str) -> List[Dict[str, Any]]:
    res = stt_model.transcribe(video_path, fp16=False)
    return res.get("segments", []) or []


def map_transcript_to_scenes_onepass(
    segments: List[Dict[str, Any]],
    scenes: List[Tuple[float, float]],
) -> List[str]:
    out = []
    si = 0
    n = len(segments)

    for start, end in scenes:
        while si < n and float(segments[si].get("end", 0.0)) < start:
            si += 1

        buf = []
        j = si
        while j < n and float(segments[j].get("start", 0.0)) < end:
            if float(segments[j].get("end", 0.0)) > start:
                text = (segments[j].get("text") or "").strip()
                if text:
                    buf.append(text)
            j += 1

        out.append(" ".join(buf).strip())

    return out


# -----------------------------
# Pipeline v11 (FTS5 + 배치 + 정규화)
# -----------------------------
def run_arc_pipeline_v11(
    video_path: str,
    batch_size: int = 32,
    db_name: str = DB_NAME,
    vision_backend: str = "gemini",
    local_vision_model: str = LOCAL_VISION_MODEL_NAME,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일이 존재하지 않습니다: {video_path}")

    video_name = os.path.basename(video_path)
    os.makedirs(TMP_DIR, exist_ok=True)

    # 모델 로드
    stt_model = whisper.load_model(WHISPER_MODEL_NAME)
    embed_model = get_embed_model()
    vision_analyzer = build_vision_analyzer(
        backend=vision_backend,
        model_name=VISION_MODEL_NAME,
        local_model_name=local_vision_model,
        hf_token=hf_token,
        local_files_only=local_files_only,
    )

    conn = init_db(db_name)
    cur = conn.cursor()

    print(f"\n[START] {video_name} 분석 시작...")

    # 1) Scene detect (+ fallback)
    try:
        scene_list = detect(video_path, ContentDetector(threshold=SCENE_THRESHOLD))
        scenes = [(scene[0].get_seconds(), scene[1].get_seconds()) for scene in scene_list]
    except Exception as exc:
        print(f"  [WARN] SceneDetect 실패: {exc}")
        scenes = []

    if not scenes:
        dur = safe_video_duration(video_path)
        if dur <= 0:
            dur = 600.0
        scenes = [(0.0, dur)]
        print(f"  (fallback) 씬 감지 실패 → 전체 1개 씬 처리. duration={dur:.1f}s")

    # 2) STT (+ 안전)
    try:
        segments = transcribe_whisper(stt_model, video_path)
    except Exception as exc:
        print(f"  [WARN] STT 실패: {exc}")
        segments = []

    # 3) 씬별 대사 매핑(1-pass)
    scene_texts = map_transcript_to_scenes_onepass(segments, scenes)

    # 4) 키프레임 + Vision
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"비디오를 열 수 없습니다: {video_path}")

    scene_rows: List[Dict[str, Any]] = []
    for i, ((start, end), text) in enumerate(zip(scenes, scene_texts)):
        mid = (start + end) / 2.0
        kf_path = os.path.join(TMP_DIR, f"kf_{i:05d}.jpg")

        summary, tags, vision_error = "", [], None
        if extract_keyframe_with_cap(cap, mid, kf_path):
            summary, tags, vision_error = vision_analyzer.analyze(kf_path)
        else:
            vision_error = "키프레임 추출 실패"

        try:
            if os.path.exists(kf_path):
                os.remove(kf_path)
        except Exception:
            pass

        combined = " ".join([t for t in [text, summary, " ".join(tags)] if t]).strip()
        if not combined:
            combined = f"{video_name} scene {i}"

        # tags는 CSV로 저장(FTS5/LIKE 둘 다 대응)
        tags_csv = ",".join(tags)

        scene_rows.append(
            {
                "start": float(start),
                "end": float(end),
                "text": text,
                "vision": summary,
                "tags": tags_csv,
                "combined": combined,
            }
        )

        if vision_error:
            print(f"  ({i + 1}/{len(scenes)}) OK [Vision WARN: {vision_error}]")
        else:
            print(f"  ({i + 1}/{len(scenes)}) OK [tags: {tags_csv}]")

    cap.release()

    # 5) 배치 임베딩 + 정규화(저장 시점)
    print(f">>> {len(scene_rows)}개 씬 임베딩 시작 (Batch Size: {batch_size})")
    all_texts = [row["combined"] or "empty" for row in scene_rows]

    vectors = []
    for i in range(0, len(all_texts), batch_size):
        batch = all_texts[i : i + batch_size]
        batch_vecs = embed_model.encode(batch, convert_to_numpy=True).astype(np.float32)
        norms = np.linalg.norm(batch_vecs, axis=1, keepdims=True)
        batch_vecs = batch_vecs / (norms + 1e-12)  # normalize
        vectors.append(batch_vecs)

    final_vectors = np.vstack(vectors).astype(np.float32)

    # 6) DB 저장 (INSERT → FTS 트리거 자동 반영)
    now = datetime.now()
    for i, row in enumerate(scene_rows):
        vec = final_vectors[i]
        cur.execute(
            """
            INSERT INTO scenes (
                video_name, start_time, end_time,
                transcript, vision_summary, tags,
                embedding, embedding_dim, embedding_dtype, embed_model, vision_model,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                video_name,
                row["start"],
                row["end"],
                row["text"],
                row["vision"],
                row["tags"],
                vec.tobytes(),
                int(vec.shape[0]),
                "float32",
                EMBED_MODEL_NAME,
                VISION_MODEL_NAME,
                now,
            ),
        )

    conn.commit()
    conn.close()

    print(f"\n[SUCCESS] 분석 완료: {video_name} (scenes={len(scene_rows)}) DB={db_name}\n")


# -----------------------------
# Search v11 (FTS5 후보군 + dot ranking)
# -----------------------------
def _safe_norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x)) + 1e-12


def search_arc_v11(
    query: str,
    top_k: int = 10,
    filters: Optional[Dict[str, Any]] = None,
    candidate_limit: int = 2000,
    db_name: str = DB_NAME,
) -> List[Dict[str, Any]]:
    """
    고속 하이브리드:
      1) FTS5 MATCH로 후보군 rowid 추출(빠름)
      2) 후보군에 대해서만 embedding dot-score 계산(저장 임베딩이 normalize 되어 있으므로 dot=cosine)
    filters 예시:
      {"tags_match": "추격 OR 액션"}  # FTS MATCH 문법
      {"video_name": "ep01.mp4"}
    """
    if not query or not query.strip():
        raise ValueError("query가 비어 있습니다.")

    filters = filters or {}
    top_k = max(1, min(int(top_k), 50))
    candidate_limit = max(50, min(int(candidate_limit), 20000))

    embed_model = get_embed_model()
    q_vec = embed_model.encode(query, convert_to_numpy=True).astype(np.float32)
    q_vec = q_vec / _safe_norm(q_vec)  # normalize

    conn = sqlite3.connect(db_name)
    cur = conn.cursor()

    # (1) FTS 후보군 추출
    # 기본 전략: query를 transcript/vision_summary/tags 전체에 MATCH
    # tags만 따로 매칭하고 싶으면 filters["tags_match"] 사용
    fts_query = filters.get("fts_match")
    if not fts_query:
        # 기본값: 사용자의 query를 그대로 MATCH (공백은 AND로 동작)
        fts_query = query

    # tags_match가 있으면 tags 필드에 제한하는 것도 지원
    tags_match = filters.get("tags_match")

    # video_name 필터가 있으면 먼저 scenes에서 제한 후 fts rowid 교집합 처리
    video_name = filters.get("video_name")

    candidate_ids: List[int] = []

    try:
        if tags_match:
            # tags 필드에 대한 MATCH를 원하면 "tags:..." 형태 대신, 가상테이블 WHERE에서 tags MATCH 사용
            rows = cur.execute(
                "SELECT rowid FROM scenes_fts WHERE tags MATCH ? LIMIT ?",
                (tags_match, candidate_limit),
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT rowid FROM scenes_fts WHERE scenes_fts MATCH ? LIMIT ?",
                (fts_query, candidate_limit),
            ).fetchall()

        candidate_ids = [int(row[0]) for row in rows]
    except Exception:
        # FTS 질의 파싱 에러 대비: 후보군 없이 전체에서 벡터 검색 fallback
        candidate_ids = []
        # 운영이면 로깅 권장
        # print(f"[WARN] FTS query failed: {e}")

    # video_name 필터 적용 (교집합)
    if video_name:
        if candidate_ids:
            qmarks = ",".join(["?"] * len(candidate_ids))
            rows = cur.execute(
                f"SELECT id FROM scenes WHERE video_name=? AND id IN ({qmarks})",
                [video_name] + candidate_ids,
            ).fetchall()
            candidate_ids = [int(row[0]) for row in rows]
        else:
            # 후보군이 비어 있으면 video_name 범위 내에서만 fallback
            rows = cur.execute(
                "SELECT id FROM scenes WHERE video_name=? ORDER BY id DESC LIMIT ?",
                (video_name, candidate_limit),
            ).fetchall()
            candidate_ids = [int(row[0]) for row in rows]

    # 후보군이 여전히 비면 전체 fallback(단, limit으로 보호)
    if not candidate_ids:
        rows = cur.execute(
            "SELECT id FROM scenes ORDER BY id DESC LIMIT ?",
            (candidate_limit,),
        ).fetchall()
        candidate_ids = [int(row[0]) for row in rows]

    # (2) 후보군 상세 로드 + dot ranking
    qmarks = ",".join(["?"] * len(candidate_ids))
    rows = cur.execute(
        f"""
        SELECT id, video_name, start_time, end_time, transcript, vision_summary, tags,
               embedding, embedding_dim, embedding_dtype
        FROM scenes
        WHERE id IN ({qmarks})
        """,
        candidate_ids,
    ).fetchall()

    conn.close()

    results = []
    for row in rows:
        _id, vname, st, et, transcript, vision_summary, tags, emb, dim, dtype = row
        if not emb or not dim:
            continue
        if (dtype or "").lower() != "float32":
            continue
        vec = np.frombuffer(emb, dtype=np.float32)
        if vec.shape[0] != int(dim):
            continue

        # 저장 벡터가 normalize되어 있으므로 dot=cosine
        score = float(np.dot(q_vec, vec))

        summary = (vision_summary or "").strip()
        if not summary:
            summary = re.sub(r"\s+", " ", (transcript or "").strip())[:160]

        results.append(
            {
                "id": int(_id),
                "video": vname,
                "time": f"{float(st):.1f}-{float(et):.1f}s",
                "start_time": float(st),
                "end_time": float(et),
                "tags": (tags or "").strip(),
                "summary": summary,
                "score": score,
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def print_results(results: List[Dict[str, Any]]):
    if not results:
        print("검색 결과가 없습니다.")
        return
    for i, result in enumerate(results, 1):
        print(f"[{i}] score={result['score']:.4f} | {result['video']} | {result['time']}")
        if result["tags"]:
            print(f"    tags: {result['tags']}")
        if result["summary"]:
            print(f"    {result['summary']}")
        print("")


if __name__ == "__main__":
    # 분석 실행:
    # run_arc_pipeline_v11(
    #     "your_video.mp4",
    #     batch_size=32,
    #     vision_backend="local",
    #     hf_token=os.getenv(HF_TOKEN_ENV),
    # )

    # 검색 실행:
    # res = search_arc_v11("긴박한 추격전", top_k=10, filters={"tags_match": "추격 OR 액션"})
    # print_results(res)
    pass
