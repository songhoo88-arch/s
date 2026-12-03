import os, uuid, json, subprocess, shutil, base64, re
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
OUT = ROOT / "outputs"
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

app = FastAPI(title="사건 쇼츠 메이커")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
app.mount("/outputs", StaticFiles(directory=OUT), name="outputs")
JOBS = {}

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:])
    return p.stdout.strip()

def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=noprint_wrappers=1:nokey=1", str(path)]))

def extract_frames(video, folder):
    # 4 representative frames; images are sent to the vision model for scene context.
    pattern = str(folder / "frame_%02d.jpg")
    run(["ffmpeg", "-y", "-i", str(video), "-vf", "fps=1/15,scale=640:-1",
         "-frames:v", "4", pattern])
    return sorted(folder.glob("frame_*.jpg"))

def transcribe_source(video, folder):
    audio = folder / "source_audio.mp3"
    try:
        run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
             "-t", "180", str(audio)])
        if audio.stat().st_size < 5000:
            return ""
        client = OpenAI()
        with audio.open("rb") as f:
            result = client.audio.transcriptions.create(model="gpt-4o-mini-transcribe", file=f)
        return getattr(result, "text", "") or ""
    except Exception:
        return ""

def make_script(video, transcript, frames):
    client = OpenAI()
    content = [
        {"type": "input_text", "text":
         "이 영상 자료를 바탕으로 한국어 사건 뉴스 쇼츠 나레이션 대본을 작성해줘. "
         "총 70초 분량, 약 220~260어절이 아니라 자연스러운 한국어 낭독 기준으로 충분한 길이. "
         "구성은 강한 도입-확인된 상황-전개-현재까지 확인된 내용-마무리. "
         "영상이나 음성에서 확인되지 않는 인물 신원, 장소, 날짜, 범죄 혐의, 동기는 절대 지어내지 마. "
         "불확실하면 '영상만으로는 확인되지 않습니다'라고 표현해. "
         "사건반장 방송 문구를 베끼지 말고 독립적인 뉴스 해설 문체로 작성해. "
         "제목 한 줄과 대본만 JSON으로 반환: {title, script}. "
         "대본은 5~8개의 짧은 문단으로 나눠줘. "
         f"원본 음성 인식 결과: {transcript[:7000] or '음성 내용 없음'}"}
    ]
    for frame in frames:
        data = base64.b64encode(frame.read_bytes()).decode()
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}"})
    response = client.responses.create(
        model=os.getenv("OPENAI_TEXT_MODEL", "gpt-4.1-mini"),
        input=[{"role": "user", "content": content}]
    )
    raw = response.output_text.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        obj = json.loads(raw)
        return str(obj.get("title", "오늘의 사건")), str(obj.get("script", ""))
    except Exception:
        return "오늘의 사건", raw

def make_ass(script, path, video_duration):
    # Approximate timing by sentence length. Captions are readable, two lines max.
    sentences = [x.strip() for x in re.split(r'(?<=[.!?。])\s+|\n+', script) if x.strip()]
    if not sentences:
        sentences = [script]
    weights = [max(1, len(s)) for s in sentences]
    total = sum(weights)
    start = 0.0
    lines = [
        "[Script]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Noto Sans CJK KR,58,&H00FFFFFF,&H000000FF,&H00101010,&H99000000,"
        "1,0,0,0,100,100,0,0,3,2,0,2,70,70,230,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]
    def ts(sec):
        h = int(sec // 3600); m = int((sec % 3600) // 60); s = sec % 60
        return f"{h}:{m:02d}:{s:05.2f}"
    for sentence, weight in zip(sentences, weights):
        end = min(70.0, start + 70.0 * weight / total)
        # ASS line break for long captions
        sentence = sentence.replace("{", r"\{").replace("}", r"\}")
        if len(sentence) > 24:
            mid = len(sentence) // 2
            sentence = sentence[:mid] + r"\N" + sentence[mid:]
        lines.append(f"Dialogue: 0,{ts(start)},{ts(max(start+0.8,end))},Default,,0,0,0,,{sentence}")
        start = end
    path.write_text("\n".join(lines), encoding="utf-8")

def process_job(job_id, video_path):
    folder = WORK / job_id
    try:
        JOBS[job_id]["status"] = "영상 분석 중"
        frames = extract_frames(video_path, folder)
        transcript = transcribe_source(video_path, folder)
        title, script = make_script(video_path, transcript, frames)
        if not script.strip():
            raise RuntimeError("대본을 만들지 못했습니다.")
        JOBS[job_id]["title"] = title
        JOBS[job_id]["script"] = script
        JOBS[job_id]["status"] = "남성 음성 생성 중"
        client = OpenAI()
        audio_path = folder / "narration.mp3"
        speech = client.audio.speech.create(
            model=os.getenv("OPENAI_TTS_MODEL", "tts-1-hd"),
            voice=os.getenv("OPENAI_TTS_VOICE", "onyx"),
            input=script,
            response_format="mp3",
            speed=1.08
        )
        speech.stream_to_file(audio_path)
        JOBS[job_id]["status"] = "자막 및 영상 합성 중"
        ass = folder / "captions.ass"
        make_ass(script, ass, 70)
        out = OUT / f"{job_id}.mp4"
        # Preserve source audio quietly under narration; loop short source clips to reach 70 sec.
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(video_path),
            "-i", str(audio_path),
            "-filter_complex",
            f"[0:v]{vf},subtitles={ass.as_posix()}[v];"
            "[0:a]volume=0.12,aresample=async=1:first_pts=0[bg];"
            "[1:a]volume=1.0,aresample=async=1:first_pts=0[voice];"
            "[bg][voice]amix=inputs=2:duration=longest:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]", "-t", "70",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)
        ]
        # If the uploaded clip has no audio stream, render without the background audio mix.
        try:
            run(cmd)
        except Exception:
            cmd2 = [
                "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(video_path),
                "-i", str(audio_path), "-vf", f"{vf},subtitles={ass.as_posix()}",
                "-map", "0:v:0", "-map", "1:a:0", "-t", "70",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)
            ]
            run(cmd2)
        JOBS[job_id]["status"] = "완료"
        JOBS[job_id]["video_url"] = f"/outputs/{job_id}.mp4"
    except Exception as e:
        JOBS[job_id]["status"] = "오류"
        JOBS[job_id]["error"] = str(e)[:1200]

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.post("/api/jobs")
async def create_job(background_tasks: BackgroundTasks, video: UploadFile = File(...)):
    if not video.filename.lower().endswith((".mp4", ".mov", ".m4v", ".webm")):
        raise HTTPException(400, "MP4, MOV, M4V, WEBM 영상만 지원합니다.")
    job_id = uuid.uuid4().hex[:12]
    folder = WORK / job_id
    folder.mkdir(parents=True)
    video_path = folder / "source_video"
    with video_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)
    if video_path.stat().st_size > 500 * 1024 * 1024:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(413, "영상은 500MB 이하로 올려주세요.")
    JOBS[job_id] = {"status": "대기 중"}
    background_tasks.add_task(process_job, job_id, video_path)
    return {"job_id": job_id}

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")
    return JOBS[job_id]
