import os, uuid, shutil, threading, subprocess, re, math, unicodedata, struct, statistics
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from difflib import SequenceMatcher

DATA = Path(os.getenv("DATA_DIR", "/data"))
INBOX, OUTPUT = DATA / "inbox", DATA / "jobs"
INBOX.mkdir(parents=True, exist_ok=True); OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
MAX_CLIPS = int(os.getenv("MAX_CLIPS", "8"))
MIN_CLIP = int(os.getenv("CLIP_MIN_SECONDS", "20"))
MAX_CLIP = int(os.getenv("CLIP_MAX_SECONDS", "60"))
app = FastAPI(title="AutoClips AI")
JOBS = {}
LOCK = threading.Lock()

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-2500:])
    return p.stdout

def duration(path):
    return float(run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(path)]).strip())

def transcribe(path):
    from faster_whisper import WhisperModel
    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(path), language="pt", vad_filter=True, word_timestamps=True,
                                      beam_size=5, condition_on_previous_text=False)
    rows=[]
    for seg in segments:
        words=[{"start":float(w.start),"end":float(w.end),"word":w.word.strip()} for w in (seg.words or [])]
        rows.append({"start":float(seg.start),"end":float(seg.end),"text":seg.text.strip(),"words":words})
    return rows

# Portuguese-language signals used by the local highlight ranker.
HOOKS = [
 "presta atenção","olha isso","olha só","vou te mostrar","ninguém te conta","o segredo",
 "a verdade é","sabe o que aconteceu","não acredito","você não vai acreditar","pela primeira vez",
 "foi aí que","do nada","deu muito ruim","deu ruim","funcionou","consegui","descobri",
 "o maior erro","cometi um erro","não faça isso","nunca faça","isso mudou","inacreditável",
 "absurdo","surreal","impressionante","finalmente","inesperado","sem querer","por incrível que pareça"
]
EMOTION = ["caramba","meu deus","nossa","sério","incrível","absurdo","surreal","pqp","droga",
           "excelente","perfeito","horrível","terrível","genial","sensacional","bizarro","hilário"]
PAYOFF = ["por isso","no final","resultado","foi assim","é por isso","então aconteceu","aí que está",
          "moral da história","resumindo","e foi aí","até que"]
FILLERS = ["ééé","ããã","tipo","assim","né","ahn","hum"]

def norm(s):
    s=unicodedata.normalize("NFKD",s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))

def words_count(s):
    return len(re.findall(r"\b[\w']+\b",s))

def make_windows(segments, total):
    # Build candidate windows aligned to transcript segments, avoiding cuts in the middle of sentences.
    candidates=[]
    if not segments: return candidates
    for i, first in enumerate(segments):
        start=max(0.0, first["start"]-1.5)
        best_end=min(total,start+MAX_CLIP)
        # Try endings near the target duration, preferring sentence boundaries.
        possible=[s for s in segments[i:] if MIN_CLIP <= s["end"]-start <= MAX_CLIP]
        if not possible: continue
        target=start+min(42,(MIN_CLIP+MAX_CLIP)/2)
        ending=min(possible,key=lambda s:abs(s["end"]-target))
        end=min(total,ending["end"]+1.0)
        if end-start>=MIN_CLIP:
            candidates.append((start,end))
    # Deduplicate nearly identical windows.
    unique=[]
    for a,b in candidates:
        if all(abs(a-x)>5 or abs(b-y)>8 for x,y in unique):
            unique.append((a,b))
    return unique

def score_window(start,end,segments,all_text):
    selected=[s for s in segments if s["end"]>start and s["start"]<end]
    text=" ".join(s["text"] for s in selected)
    t=norm(text)
    wc=words_count(text)
    secs=max(1,end-start)
    density=wc/secs
    # Signals are interpretable, local and do not require paid API keys.
    hook_hits=sum(1 for p in HOOKS if norm(p) in t)
    emotion_hits=sum(1 for p in EMOTION if norm(p) in t)
    payoff_hits=sum(1 for p in PAYOFF if norm(p) in t)
    questions=text.count("?")
    exclamations=text.count("!")
    # Speech density: very sparse clips are less likely to work as standalone shorts.
    density_score=max(0,min(10,(density-0.55)*9))
    # Reward a clear opening and a conclusion/punchline cue.
    opening=norm(selected[0]["text"]) if selected else ""
    opening_score=2.0 if any(norm(p) in opening for p in HOOKS) else 0
    ending=norm(selected[-1]["text"]) if selected else ""
    ending_score=1.8 if any(norm(p) in ending for p in PAYOFF) else 0
    # Penalize filler-heavy transcripts and clips that start/end mid-thought.
    filler_count=sum(t.count(norm(f)) for f in FILLERS)
    filler_penalty=min(2.5,filler_count*0.18)
    start_boundary=1.0 if selected and abs(selected[0]["start"]-start)<3 else 0
    end_boundary=1.0 if selected and abs(selected[-1]["end"]-end)<3 else 0
    duration_score=max(0,2-abs(secs-40)/18)
    # Distinctiveness against whole-video transcript, using token variety.
    tokens=re.findall(r"\w+",t)
    diversity=len(set(tokens))/max(1,len(tokens))
    diversity_score=diversity*2
    score=(density_score + hook_hits*2.4 + emotion_hits*1.25 + payoff_hits*1.5 +
           min(questions,3)*0.55 + min(exclamations,3)*0.35 + opening_score + ending_score +
           start_boundary + end_boundary + duration_score + diversity_score - filler_penalty)
    reasons=[]
    if hook_hits: reasons.append("frase de impacto")
    if emotion_hits: reasons.append("emoção/reação")
    if payoff_hits: reasons.append("conclusão ou punchline")
    if questions: reasons.append("pergunta")
    if density_score>=5: reasons.append("fala dinâmica")
    return {"start":round(start,2),"end":round(end,2),"score":round(score,2),
            "title":(selected[0]["text"][:100] if selected else "Momento em destaque"),
            "reason":", ".join(reasons) or "trecho com fala contínua",
            "transcript":text}

def extract_audio_features(path,total):
    """Extract mono PCM and compute short-window RMS/peak without extra dependencies."""
    pcm=DATA/(uuid.uuid4().hex+'.pcm')
    try:
        subprocess.run(["ffmpeg","-y","-i",str(path),"-vn","-ac","1","-ar","8000","-f","s16le",str(pcm)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
        raw=pcm.read_bytes(); count=len(raw)//2
        samples=struct.unpack("<"+"h"*count,raw[:count*2]); hop=4000; features=[]
        for i in range(0,len(samples),hop):
            chunk=samples[i:i+hop]
            if not chunk: continue
            features.append({"start":i/8000,"end":min(total,(i+len(chunk))/8000),
                             "rms":math.sqrt(sum(x*x for x in chunk)/len(chunk))/32768,
                             "peak":max(abs(x) for x in chunk)/32768})
        return features
    except Exception:
        return []
    finally:
        pcm.unlink(missing_ok=True)

def detect_scene_changes(path):
    """Detect visual scene transitions using FFmpeg's scene score."""
    try:
        p=subprocess.run(["ffmpeg","-i",str(path),"-vf","select='gt(scene,0.32)',showinfo","-an","-f","null","-"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        return [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9.]+)",p.stderr)]
    except Exception:
        return []

def feature_mean(features,start,end,key):
    vals=[x[key] for x in features if x["end"]>start and x["start"]<end]
    return statistics.mean(vals) if vals else 0

def choose_clips(segments,total,audio=None,scenes=None):
    audio=audio or []; scenes=scenes or []
    windows=make_windows(segments,total); ranked=[]
    baseline=statistics.mean([x["rms"] for x in audio]) if audio else 0
    for a,b in windows:
        c=score_window(a,b,segments,"")
        rms=feature_mean(audio,a,b,"rms"); peak=feature_mean(audio,a,b,"peak")
        relative=(rms/baseline) if baseline>0 else 1
        audio_score=max(-1.5,min(3.0,(relative-1)*2))+min(1.5,peak*3)
        scene_count=sum(1 for t in scenes if a<t<b)
        scene_score=min(2.0,scene_count*.35)
        # Contextual continuity: reward clips beginning/ending near transcript boundaries;
        # penalize openings that clearly continue a previous sentence.
        chosen=[x for x in segments if x["end"]>a and x["start"]<b]
        first=norm(chosen[0]["text"]) if chosen else ""
        last=norm(chosen[-1]["text"]) if chosen else ""
        dangling=any(first.startswith(x) for x in ["e ","mas ","porque ","entao ","daí ","so que "])
        context_score=(1.0 if chosen and abs(chosen[0]["start"]-a)<2.5 else 0)+(1.0 if chosen and abs(chosen[-1]["end"]-b)<2.5 else 0)-(.8 if dangling else 0)
        c["score"]=round(c["score"]+audio_score+scene_score+context_score,2)
        reasons=[c["reason"]]
        if audio_score>1.2: reasons.append("energia de áudio alta")
        if scene_count: reasons.append("mudanças visuais")
        if dangling: reasons.append("início pode depender do contexto anterior")
        c["reason"]=", ".join(reasons)
        ranked.append(c)
    ranked.sort(key=lambda x:x["score"],reverse=True); selected=[]
    for c in ranked:
        overlap=max([max(0,min(c["end"],x["end"])-max(c["start"],x["start"])) / max(1,max(c["end"],x["end"])-min(c["start"],x["start"])) for x in selected] or [0])
        if overlap<.28: selected.append(c)
        if len(selected)>=MAX_CLIPS: break
    return sorted(selected,key=lambda x:x["start"])

def make_ass(segments,start,end,ass_path):
    def ts(sec):
        cs=max(0,int(round(sec*100)))
        return f"{cs//360000}:{(cs//6000)%60:02}:{(cs//100)%60:02}.{cs%100:02}"
    header="""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,66,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,70,70,280,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines=[header]
    for seg in segments:
        words=[w for w in seg.get("words",[]) if w["end"]>start and w["start"]<end]
        if words:
            for i in range(0,len(words),5):
                group=words[i:i+5]; st=max(start,group[0]["start"]); en=min(end,group[-1]["end"])
                chunks=[]
                for w in group:
                    dur=max(1,int((w["end"]-w["start"])*100))
                    safe=w["word"].replace("{","").replace("}","").replace("\\","")
                    chunks.append(r"{\k"+str(dur)+"}"+safe)
                lines.append(f"Dialogue: 0,{ts(st-start)},{ts(max(st+0.15,en)-start)},Default,,0,0,0,,{' '.join(chunks)}")
        else:
            st=max(start,seg["start"]); en=min(end,seg["end"])
            txt=seg["text"].replace("{","").replace("}","").replace("\\","")
            lines.append(f"Dialogue: 0,{ts(st-start)},{ts(max(st+0.2,en)-start)},Default,,0,0,0,,{txt}")
    ass_path.write_text("\n".join(lines),encoding="utf-8")

def render_clip(source,jobdir,idx,clip,segments):
    ass=jobdir/f"clip_{idx}.ass"; out=jobdir/f"clip_{idx}.mp4"
    make_ass(segments,clip["start"],clip["end"],ass)
    ass_filter=str(ass).replace("\\","/").replace(":","\\:")
    vf=f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,subtitles='{ass_filter}'"
    run(["ffmpeg","-y","-ss",str(clip["start"]),"-i",str(source),"-t",str(clip["end"]-clip["start"]),
         "-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","128k","-movflags","+faststart",str(out)])
    return out

def process(job_id,source):
    jobdir=OUTPUT/job_id; jobdir.mkdir(parents=True,exist_ok=True)
    try:
        with LOCK: JOBS[job_id]["status"]="transcribing"; JOBS[job_id]["progress"]=8
        total=duration(source)
        segments=transcribe(source)
        with LOCK: JOBS[job_id]["status"]="analyzing audio and scenes"; JOBS[job_id]["progress"]=30
        audio=extract_audio_features(source,total)
        scenes=detect_scene_changes(source)
        with LOCK: JOBS[job_id]["status"]="ranking best moments"; JOBS[job_id]["progress"]=45
        clips=choose_clips(segments,total,audio,scenes)
        if not clips: raise RuntimeError("Não encontramos fala suficiente para gerar cortes.")
        results=[]
        for i,c in enumerate(clips,1):
            with LOCK:
                JOBS[job_id]["status"]=f"rendering clip {i}/{len(clips)}"
                JOBS[job_id]["progress"]=38+int(60*i/len(clips))
            out=render_clip(source,jobdir,i,c,segments)
            results.append({"id":i,"title":c["title"],"reason":c["reason"],
                            "score":c["score"],"start":round(c["start"],1),"end":round(c["end"],1),
                            "file":f"/download/{job_id}/{out.name}"})
        with LOCK: JOBS[job_id].update(status="completed",progress=100,clips=results)
    except Exception as e:
        with LOCK: JOBS[job_id].update(status="error",error=str(e)[-1500:])
    finally:
        try: source.unlink(missing_ok=True)
        except: pass

@app.get("/",response_class=HTMLResponse)
def home(): return HTML

@app.post("/api/jobs")
async def create_job(background_tasks:BackgroundTasks,file:Optional[UploadFile]=File(None),url:Optional[str]=Form(None)):
    if not file and not url: raise HTTPException(400,"Envie um vídeo ou informe uma URL.")
    jid=uuid.uuid4().hex[:12]; dest=INBOX/f"{jid}.source"
    if file:
        suffix=Path(file.filename or "video.mp4").suffix.lower()
        if suffix not in [".mp4",".mov",".mkv",".webm",".m4v"]: raise HTTPException(400,"Formato não suportado.")
        with dest.open("wb") as f: shutil.copyfileobj(file.file,f)
    else:
        if not url.startswith(("https://","http://")): raise HTTPException(400,"URL inválida.")
        try:
            run(["yt-dlp","--no-playlist","--max-filesize","8G","-f","bv*+ba/b","--merge-output-format","mp4","-o",str(dest)+".%(ext)s",url])
            candidates=list(INBOX.glob(jid+".source.*"))
            if not candidates: raise RuntimeError("Download não gerou arquivo.")
            candidates[0].rename(dest)
        except Exception as e:
            raise HTTPException(400,"Não foi possível importar essa URL. Verifique se o vídeo é público e permitido. "+str(e)[-400:])
    with LOCK: JOBS[jid]={"id":jid,"status":"queued","progress":0,"clips":[]}
    background_tasks.add_task(process,jid,dest)
    return {"id":jid,"status":"queued"}

@app.get("/api/jobs/{jid}")
def job_status(jid:str):
    with LOCK: data=JOBS.get(jid)
    if not data: raise HTTPException(404,"Job não encontrado.")
    return data

@app.get("/download/{jid}/{filename}")
def download(jid:str,filename:str):
    path=OUTPUT/jid/filename
    if not path.exists() or path.parent!=OUTPUT/jid: raise HTTPException(404,"Arquivo não encontrado.")
    return FileResponse(path,media_type="video/mp4",filename=filename)

@app.get("/health")
def health(): return {"ok":True}

HTML = r"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AutoClips AI</title>
<style>
:root{color-scheme:dark;--bg:#090b12;--panel:#121725;--line:#252d40;--muted:#9aa6bc;--accent:#8b5cf6;--cyan:#22d3ee}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 15% 0%,#24174b 0,transparent 35%),var(--bg);color:#f7f8fc;font:15px Inter,system-ui,sans-serif}.wrap{max-width:1000px;margin:auto;padding:32px 20px 70px}.nav{display:flex;justify-content:space-between;align-items:center;margin-bottom:55px}.logo{font-weight:900;letter-spacing:1px}.logo b{color:var(--cyan)}.pill{border:1px solid #34534f;color:#7de5c4;border-radius:30px;padding:7px 12px;font-size:12px}.hero{text-align:center;margin-bottom:35px}.eyebrow{color:#c4b5fd;text-transform:uppercase;letter-spacing:2px;font-size:12px;font-weight:700}.hero h1{font-size:clamp(38px,7vw,66px);line-height:1.02;letter-spacing:-2px;margin:15px auto;max-width:800px}.grad{background:linear-gradient(90deg,#a78bfa,#22d3ee);color:transparent;background-clip:text}.hero p{color:var(--muted);font-size:17px;max-width:640px;margin:auto;line-height:1.6}.panel{max-width:760px;margin:30px auto;background:linear-gradient(145deg,#171e30,#101522);border:1px solid var(--line);border-radius:22px;padding:25px;box-shadow:0 25px 80px #0008}.tabs{display:flex;gap:8px;margin-bottom:20px}.tab{flex:1;border:1px solid var(--line);background:#0c111d;color:#aeb8ca;padding:12px;border-radius:12px;cursor:pointer}.tab.active{background:#292047;border-color:#7657c9;color:white}label{display:block;font-weight:650;margin:14px 0 9px}.field{width:100%;background:#090e19;border:1px solid #30394d;color:white;border-radius:12px;padding:15px;font-size:14px}.drop{border:1px dashed #56617b;border-radius:14px;padding:24px;text-align:center;background:#0b111d}.drop input{max-width:100%;margin-top:12px}.hint,.small{color:var(--muted);font-size:12px;margin-top:8px}.submit{width:100%;border:0;border-radius:12px;padding:16px;margin-top:20px;background:linear-gradient(90deg,#8b5cf6,#4f8df7);font-weight:850;color:white;font-size:15px;cursor:pointer}.submit:disabled{opacity:.55}.status{display:none;margin-top:20px;border:1px solid var(--line);border-radius:14px;padding:17px;background:#0b111d}.bar{height:8px;background:#293247;border-radius:20px;overflow:hidden;margin:12px 0}.bar span{display:block;height:100%;width:0;background:linear-gradient(90deg,#8b5cf6,#22d3ee)}.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-top:15px}.clip{border:1px solid var(--line);border-radius:12px;padding:14px;background:#141b2a}.clip a{color:#9ddfff;text-decoration:none;font-weight:700}.tag{display:inline-block;border:1px solid #4d4075;color:#d6c9ff;padding:4px 7px;border-radius:20px;font-size:10px;margin:3px 0}.features{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin-top:25px}.feature{border:1px solid var(--line);background:#101522;border-radius:16px;padding:17px}.feature p{color:var(--muted);font-size:13px;line-height:1.5}footer{text-align:center;color:#65718a;font-size:12px;margin-top:50px}@media(max-width:650px){.wrap{padding:22px 14px}.panel{padding:17px}.features{grid-template-columns:1fr}}
</style></head><body><main class="wrap"><div class="nav"><div class="logo">AUTO<b>CLIPS</b> AI</div><div class="pill">● Análise inteligente local</div></div>
<section class="hero"><div class="eyebrow">Motor de melhores momentos · versão 3</div><h1>Encontre o momento. <span class="grad">Crie o corte.</span></h1><p>A IA combina transcrição, energia do áudio e mudanças de cena para ranquear momentos e gerar cortes verticais legendados.</p></section>
<section class="panel"><div class="tabs"><button class="tab active" id="urlTab" onclick="mode('url')">Colar link</button><button class="tab" id="fileTab" onclick="mode('file')">Enviar vídeo</button></div>
<form id="form"><div id="urlBox"><label>Link da live gravada ou vídeo</label><input class="field" id="url" placeholder="Cole um link público compatível..."></div><div id="fileBox" style="display:none"><label>Arquivo de vídeo</label><div class="drop">Selecione seu vídeo<input type="file" id="file" accept="video/*"></div><div class="hint">MP4, MOV, MKV ou WebM.</div></div><button class="submit" id="submit">✦ ENCONTRAR MELHORES MOMENTOS</button></form>
<div class="status" id="status"><strong id="state">Preparando...</strong><div class="bar"><span id="progress"></span></div><div class="small" id="detail">Transcrevendo e analisando o vídeo.</div><div class="clips" id="clips"></div></div></section>
<section class="features"><div class="feature"><strong>🎯 Ganchos e frases fortes</strong><p>Detecta expressões de impacto, surpresa, curiosidade e histórias.</p></div><div class="feature"><strong>🔥 Reações e punchlines</strong><p>Considera emoção, perguntas, exclamações e pistas de conclusão.</p></div><div class="feature"><strong>🧠 Cortes variados</strong><p>Evita entregar vários vídeos quase iguais e prioriza trechos independentes.</p></div></section><footer>AutoClips AI · A classificação é automática e pode precisar de revisão humana.</footer></main>
<script>
let current='url';function mode(m){current=m;urlBox.style.display=m==='url'?'block':'none';fileBox.style.display=m==='file'?'block':'none';urlTab.classList.toggle('active',m==='url');fileTab.classList.toggle('active',m==='file')}
form.addEventListener('submit',async e=>{e.preventDefault();let fd=new FormData();if(current==='url'){if(!url.value.trim())return alert('Cole o link.');fd.append('url',url.value.trim())}else{if(!file.files[0])return alert('Selecione o vídeo.');fd.append('file',file.files[0])}submit.disabled=true;submit.textContent='ANALISANDO...';status.style.display='block';clips.innerHTML='';try{let r=await fetch('/api/jobs',{method:'POST',body:fd}),j=await r.json();if(!r.ok)throw Error(j.detail);poll(j.id)}catch(e){state.textContent='Falha ao iniciar';detail.textContent=e.message;reset()}});
async function poll(id){try{let r=await fetch('/api/jobs/'+id),j=await r.json();state.textContent=j.status==='completed'?'Melhores momentos encontrados!':j.status==='error'?'Erro no processamento':'IA: '+j.status;progress.style.width=(j.progress||0)+'%';detail.textContent=j.error||(j.status==='completed'?'Baixe seus cortes.':'A IA está trabalhando. O tempo depende da duração e do servidor.');if(j.status==='completed'){clips.innerHTML=j.clips.map(c=>`<div class="clip"><b>Corte ${c.id}</b><div class="tag">Pontuação ${c.score}</div><p class="small">${c.start}s – ${c.end}s</p><p>${esc(c.title)}</p><p class="small">Sinais: ${esc(c.reason)}</p><a href="${c.file}">↓ Baixar MP4</a></div>`).join('');reset()}else if(j.status==='error')reset();else setTimeout(()=>poll(id),4000)}catch(e){detail.textContent='Conexão interrompida. Atualize e tente novamente.';reset()}}
function reset(){submit.disabled=false;submit.textContent='✦ ENCONTRAR MELHORES MOMENTOS'}function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
</script></body></html>"""
