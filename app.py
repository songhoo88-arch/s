import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Dict, Any, List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from openai import OpenAI

app = FastAPI(title="사건 쇼츠 메이커")

BASE_DIR = Path(tempfile.gettempdir()) / "shorts_maker_jobs"
BASE_DIR.mkdir(parents=True, exist_ok=True)

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def set_job(job_id: str, **kwargs: Any) -> None:
    with JOBS_LOCK:
        job = JOBS.setdefault(job_id, {})
        job.update(kwargs)


def get_job(job_id: str) -> Dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


def find_korean_font() -> str:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def split_text_chunks(text: str, max_len: int = 14) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    words = clean.split(" ")
    chunks: List[str] = []
    cur = ""
    for w in words:
        if len(w) > max_len:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(w), max_len):
                chunks.append(w[i : i + max_len])
            continue
        candidate = f"{cur} {w}".strip() if cur else w
        if len(candidate) <= max_len:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            cur = w
    if cur:
        chunks.append(cur)
    return chunks


def build_srt_from_verbose(transcription: Any, fallback_text: str) -> str:
    segments = getattr(transcription, "segments", None) or []
    entries: List[str] = []
    idx = 1

    if segments:
        for seg in segments:
            s_text = (getattr(seg, "text", "") or "").strip()
            if not s_text:
                continue
            start = float(getattr(seg, "start", 0.0) or 0.0)
            end = float(getattr(seg, "end", start + 1.5) or (start + 1.5))
            if end <= start:
                end = start + 1.2
            parts = split_text_chunks(s_text, max_len=14)
            if not parts:
                parts = [s_text]
            dur = (end - start) / len(parts)
            for p_i, part in enumerate(parts):
                p_start = start + dur * p_i
                p_end = start + dur * (p_i + 1)
                entries.append(
                    f"{idx}\n{format_srt_time(p_start)} --> {format_srt_time(p_end)}\n{part}\n"
                )
                idx += 1

    if not entries:
        parts = split_text_chunks(fallback_text, max_len=14) or [fallback_text.strip()]
        cursor = 0.0
        for part in parts:
            dur = max(1.2, min(3.5, len(part) * 0.16))
            entries.append(
                f"{idx}\n{format_srt_time(cursor)} --> {format_srt_time(cursor + dur)}\n{part}\n"
            )
            cursor += dur
            idx += 1

    return "\n".join(entries)


def run_cmd(cmd: List[str], step_name: str) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or "")[-1000:]
        raise RuntimeError(f"{step_name} 실패: {err_tail}")


def process_video_job(job_id: str, input_path: Path, work_dir: Path) -> None:
    try:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 환경변수가 설정되어 있지 않아.")

        client = OpenAI(api_key=api_key)

        set_job(job_id, status="processing", step="원본 오디오 추출 중...", progress=15)
        raw_audio = work_dir / "raw_audio.mp3"
        run_cmd(
            [
                "ffmpeg", "-y", "-i", str(input_path),
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
                str(raw_audio),
            ],
            "원본 오디오 추출",
        )

        set_job(job_id, status="processing", step="원본 음성 인식(Whisper) 중...", progress=35)
        with raw_audio.open("rb") as f:
            raw_transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="ko",
            )
        source_text = (getattr(raw_transcript, "text", "") or "").strip()

        set_job(job_id, status="processing", step="사건 쇼츠 대본 작성 중...", progress=50)
        prompt_context = (
            source_text[:3000]
            if source_text
            else "음성이 없는 영상이야. 긴장감 있는 사건 요약 쇼츠 나레이션 대본을 한국어로 180자 내외로 작성해 줘."
        )
        chat_res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "너는 60초 이내 세로형 사건·미스터리 쇼츠 나레이션 작가야. "
                        "불필요한 인사말이나 이모지 없이, 몰입감 있는 한국어 나레이션 대본만 150~240자 분량으로 출력해."
                    ),
                },
                {
                    "role": "user",
                    "content": f"다음 내용을 바탕으로 사건 쇼츠 나레이션 대본을 만들어 줘:\n{prompt_context}",
                },
            ],
            temperature=0.7,
        )
        script_text = (chat_res.choices[0].message.content or "").strip()
        if not script_text:
            script_text = "이 사건의 진짜 반전은 지금부터 시작됩니다."

        set_job(job_id, status="processing", step="나레이션 음성(TTS) 생성 중...", progress=65)
        narration_mp3 = work_dir / "narration.mp3"
        tts_res = client.audio.speech.create(
            model="tts-1",
            voice="onyx",
            input=script_text,
        )
        tts_res.stream_to_file(str(narration_mp3))

        set_job(job_id, status="processing", step="나레이션 타임스탬프 및 자막 생성 중...", progress=78)
        with narration_mp3.open("rb") as f:
            narration_verbose = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="ko",
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        srt_content = build_srt_from_verbose(narration_verbose, script_text)
        srt_path = work_dir / "subtitles.srt"
        srt_path.write_text(srt_content, encoding="utf-8")

        set_job(job_id, status="processing", step="9:16 세로 영상 및 자막 합성 중...", progress=88)
        output_mp4 = work_dir / "shorts_with_subtitles.mp4"
        font_path = find_korean_font()
        srt_escaped = str(srt_path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

        vf_filter = (
            "scale=1080:1920:force_original_aspect_ratio=decrease,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,"
            f"subtitles='{srt_escaped}':force_style='FontName=Noto Sans CJK KR,FontSize=22,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Shadow=1,Alignment=2,MarginV=140'"
        )
        if os.path.exists(font_path):
            os.environ.setdefault("FONTCONFIG_FILE", "/etc/fonts/fonts.conf")

        run_cmd(
            [
                "ffmpeg", "-y",
                "-stream_loop", "-1", "-i", str(input_path),
                "-i", str(narration_mp3),
                "-vf", vf_filter,
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "24",
                "-c:a", "aac",
                "-b:a", "128k",
                "-shortest",
                "-movflags", "+faststart",
                str(output_mp4),
            ],
            "쇼츠 영상 및 자막 합성",
        )

        set_job(
            job_id,
            status="done",
            step="완료! 자막이 포함된 쇼츠가 준비됐어.",
            progress=100,
            script=script_text,
            download_url=f"/api/jobs/{job_id}/download",
        )
    except Exception as exc:
        set_job(
            job_id,
            status="error",
            step="처리 중 오류가 발생했어.",
            progress=100,
            error=str(exc),
        )
    finally:
        if input_path.exists():
            try:
                input_path.unlink()
            except OSError:
                pass


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:12]
    work_dir = BASE_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "input.mp4").suffix or ".mp4"
    input_path = work_dir / f"source{ext}"

    with input_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    set_job(job_id, status="queued", step="대기열 등록 완료", progress=5, error=None, script="")

    t = threading.Thread(target=process_video_job, args=(job_id, input_path, work_dir), daemon=True)
    t.start()

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def read_job(job_id: str) -> Dict[str, Any]:
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없어.")
    return job


@app.get("/api/jobs/{job_id}/download")
async def download_job(job_id: str) -> FileResponse:
    job = get_job(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="아직 다운로드할 영상이 없어.")
    out_file = BASE_DIR / job_id / "shorts_with_subtitles.mp4"
    if not out_file.exists():
        raise HTTPException(status_code=404, detail="결과 영상 파일이 없어.")
    return FileResponse(path=str(out_file), media_type="video/mp4", filename=f"shorts_{job_id}.mp4")


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>사건 쇼츠 메이커</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background:#0f1117; color:#f3f4f6; max-width:640px; margin:40px auto; padding:0 16px; }
    .card { background:#181b24; border:1px solid #2a2f3d; border-radius:14px; padding:20px; margin-bottom:16px; }
    button { background:#3b82f6; color:#fff; border:none; border-radius:10px; padding:12px 18px; font-size:15px; font-weight:600; cursor:pointer; }
    button:disabled { opacity:0.5; cursor:not-allowed; }
    .bar-wrap { width:100%; height:10px; background:#262b38; border-radius:999px; overflow:hidden; margin:12px 0; }
    .bar { height:100%; width:0%; background:#22c55e; transition:width 0.3s ease; }
    .err { color:#f87171; white-space:pre-wrap; font-size:13px; margin-top:10px; }
    pre { background:#10131a; padding:12px; border-radius:10px; white-space:pre-wrap; font-size:13px; color:#d1d5db; }
    a.btn { display:inline-block; margin-top:12px; background:#16a34a; color:#fff; text-decoration:none; padding:10px 16px; border-radius:10px; font-weight:600; }
  </style>
</head>
<body>
  <h1>사건 쇼츠 메이커 (자막 자동 합성)</h1>
  <div class="card">
    <h3>1. 원본 영상 선택</h3>
    <input id="videoInput" type="file" accept="video/*" />
    <div style="margin-top:14px;">
      <button id="startBtn">AI 자동 편집 시작</button>
    </div>
  </div>

  <div class="card">
    <h3>2. 제작 진행 상황</h3>
    <div id="stepText">대기 중</div>
    <div class="bar-wrap"><div id="bar" class="bar"></div></div>
    <div id="errBox" class="err"></div>
    <div id="resultBox" style="display:none;">
      <h4>생성된 나레이션 대본</h4>
      <pre id="scriptBox"></pre>
      <video id="preview" controls style="width:100%; max-height:460px; border-radius:10px; background:#000;"></video>
      <div><a id="downloadLink" class="btn" download>쇼츠 영상 다운로드</a></div>
    </div>
  </div>

  <script>
    const startBtn = document.getElementById("startBtn");
    const videoInput = document.getElementById("videoInput");
    const stepText = document.getElementById("stepText");
    const bar = document.getElementById("bar");
    const errBox = document.getElementById("errBox");
    const resultBox = document.getElementById("resultBox");
    const scriptBox = document.getElementById("scriptBox");
    const preview = document.getElementById("preview");
    const downloadLink = document.getElementById("downloadLink");

    let timer = null;

    startBtn.addEventListener("click", async () => {
      errBox.textContent = "";
      resultBox.style.display = "none";
      const file = videoInput.files[0];
      if (!file) {
        errBox.textContent = "먼저 영상 파일을 선택해 줘.";
        return;
      }

      startBtn.disabled = true;
      stepText.textContent = "영상 업로드 중...";
      bar.style.width = "8%";

      try {
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch("/api/jobs", { method: "POST", body: fd });
        if (!res.ok) {
          throw new Error("업로드 실패 (HTTP " + res.status + ")");
        }
        const data = await res.json();
        pollJob(data.job_id);
      } catch (e) {
        errBox.textContent = e.message || String(e);
        startBtn.disabled = false;
      }
    });

    function pollJob(jobId) {
      if (timer) clearInterval(timer);
      timer = setInterval(async () => {
        try {
          const res = await fetch("/api/jobs/" + jobId);
          if (!res.ok) {
            throw new Error("상태 조회 응답 오류 (HTTP " + res.status + ")");
          }
          const job = await res.json();
          stepText.textContent = job.step || "진행 중...";
          bar.style.width = (job.progress || 0) + "%";

          if (job.status === "done") {
            clearInterval(timer);
            startBtn.disabled = false;
            resultBox.style.display = "block";
            scriptBox.textContent = job.script || "";
            preview.src = job.download_url;
            downloadLink.href = job.download_url;
          } else if (job.status === "error") {
            clearInterval(timer);
            startBtn.disabled = false;
            errBox.textContent = job.error || "알 수 없는 오류";
          }
        } catch (e) {
          clearInterval(timer);
          startBtn.disabled = false;
          errBox.textContent = "상태확인실패: " + (e.message || String(e));
        }
      }, 2000);
    }
  </script>
</body>
</html>
"""
