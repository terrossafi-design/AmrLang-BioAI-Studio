import asyncio
import gc
import math
import os
import re
import subprocess
import time
from collections import Counter

import cv2
import edge_tts
import numpy as np
import psutil
import torch
import torch.nn as nn
import uvicorn
from deep_translator import GoogleTranslator
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="AmrLang Bio-AI & Richa Distributed GPU Worker")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
models_store = {}
vars_store = {}
pipe_img = None

CODON_TABLE = {
    'AUG':'M','UUU':'F','UUC':'F','UUA':'L','UUG':'L','CUU':'L','CUC':'L','CUA':'L','CUG':'L',
    'AUU':'I','AUC':'I','AUA':'I','GUU':'V','GUC':'V','GUA':'V','GUG':'V','UCU':'S','UCC':'S',
    'UCA':'S','UCG':'S','CCU':'P','CCC':'P','CCA':'P','CCG':'P','ACU':'T','ACC':'T','ACA':'T',
    'ACG':'T','GCU':'A','GCC':'A','GCA':'A','GCG':'A','UAU':'Y','UAC':'Y','UAA':'*','UAG':'*',
    'CAU':'H','CAC':'H','CAA':'Q','CAG':'Q','AAU':'N','AAC':'N','AAA':'K','AAG':'K','GAU':'D',
    'GAC':'D','GAA':'E','GAG':'E','UGU':'C','UGC':'C','UGA':'*','UGG':'W','CGU':'R','CGC':'R',
    'CGA':'R','CGG':'R','AGU':'S','AGC':'S','AGA':'R','AGG':'R','GGU':'G','GGC':'G','GGA':'G','GGG':'G'
}

def get_img_pipe():
    global pipe_img
    if pipe_img is None:
        pipe_img = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
        ).to(device)
    return pipe_img

class GpuRequest(BaseModel):
    code: str
    mode: str = "amrlang"

class SwarmRequest(BaseModel):
    problem: str = "optimisation"
    agents: list[str] = ["Khawarizmi", "Jazry", "Razi", "Kindi", "Richa"]
    iterations: int = 200
    quantization: str = "NF4"

class BioRequest(BaseModel):
    dna_sequence: str
    organism: str = "AmrDNA Sample"

class CinemaRequest(BaseModel):
    prompt: str
    narration: str = ""
    lang: str = "ar"
    num_frames: int = 33

class FullMovieRequest(BaseModel):
    scenario: str
    lang: str = "ar"
    max_scenes: int = 4

@app.get("/health")
def health():
    ram = psutil.virtual_memory()
    info = {
        "status": "online",
        "gpu": "CPU Node",
        "vram_total_gb": 0,
        "vram_free_gb": 0,
        "ram_used_pct": ram.percent,
        "ram_total_gb": round(ram.total / (1024**3), 1)
    }
    if device == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_total_gb"] = round(total_b / (1024**3), 1)
        info["vram_free_gb"] = round(free_b / (1024**3), 1)
    return info

@app.post("/execute_gpu")
def execute_gpu(req: GpuRequest):
    t0 = time.time()
    logs = []
    for raw_line in req.code.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("note "):
            continue
        m = re.match(r"créer réseau (\w+) entrées (\d+) cachés (\d+) sorties (\d+)", line, re.I)
        if m:
            name, n_in, n_hid, n_out = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            models_store[name] = nn.Sequential(nn.Linear(n_in, n_hid), nn.GELU(), nn.Linear(n_hid, n_out), nn.Sigmoid()).to(device)
            logs.append(f"Network '{name}' ({n_in}->{n_hid}->{n_out}) initialized on {device.upper()}.")
        m = re.match(r"entraîner réseau (\w+) entrée ([0-9.\s-]+) cible ([0-9.\s-]+) époques (\d+) taux ([0-9.]+)", line, re.I)
        if m and m.group(1) in models_store:
            name = m.group(1)
            X = torch.tensor([[float(v) for v in m.group(2).split()]], dtype=torch.float32, device=device)
            Y = torch.tensor([[float(v) for v in m.group(3).split()]], dtype=torch.float32, device=device)
            opt = torch.optim.Adam(models_store[name].parameters(), lr=float(m.group(5)))
            for _ in range(int(m.group(4))):
                opt.zero_grad()
                loss = nn.MSELoss()(models_store[name](X), Y)
                loss.backward()
                opt.step()
            logs.append(f"Trained '{name}' | Final Loss: {loss.item():.6f}")
        m = re.match(r"prédire réseau (\w+) entrée ([0-9.\s-]+) dans (\w+)", line, re.I)
        if m and m.group(1) in models_store:
            with torch.no_grad():
                pred = models_store[m.group(1)](torch.tensor([[float(v) for v in m.group(2).split()]], dtype=torch.float32, device=device)).squeeze().tolist()
            vars_store[m.group(3)] = round(pred, 5) if isinstance(pred, float) else pred
            logs.append(f"Prediction -> {m.group(3)} = {vars_store[m.group(3)]}")
    if device == "cuda":
        torch.cuda.synchronize()
    dt = round((time.time() - t0) * 1000, 2)
    return {"output": "\n".join(logs) + f"\nGPU Time: {dt} ms", "gpu_time_ms": dt, "memory": vars_store}

@app.post("/execute_swarm")
def execute_swarm(req: SwarmRequest):
    t0 = time.time()
    results = []
    dtype = torch.float16 if req.quantization in ("NF4", "FP16") and device == "cuda" else torch.float32
    for ag in req.agents:
        ts = time.time()
        state = torch.randn((1, 128), device=device, dtype=dtype, requires_grad=True)
        target = torch.ones((1, 128), device=device, dtype=dtype)
        lr = {"Khawarizmi": 0.05, "Jazry": 0.08, "Razi": 0.03, "Kindi": 0.06, "Richa": 0.04}.get(ag, 0.05)
        for _ in range(req.iterations):
            loss = torch.mean((state - target) ** 2)
            loss.backward()
            with torch.no_grad():
                state -= lr * state.grad
                state.grad.zero_()
        if device == "cuda":
            torch.cuda.synchronize()
        results.append({
            "agent": ag,
            "score_convergence": round(max(0.0, 100.0 * (1.0 - loss.item())), 2),
            "loss": round(loss.item(), 6),
            "time_ms": round((time.time() - ts) * 1000, 2)
        })
    return {
        "status": "converged",
        "quantization": req.quantization,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU Node",
        "total_time_ms": round((time.time() - t0) * 1000, 2),
        "winner": max(results, key=lambda x: x["score_convergence"]),
        "agents_metrics": results
    }

@app.post("/analyze_bio_sequence")
def analyze_bio_sequence(req: BioRequest):
    t0 = time.time()
    seq = re.sub(r"[^ATCGatcg]", "", req.dna_sequence).upper()
    if not seq:
        return {"error": "Invalid DNA sequence (use A, T, C, G only)."}
    mrna = seq.replace("T", "U")
    protein = "".join(CODON_TABLE.get(mrna[i:i+3], "?") for i in range(0, len(mrna) - len(mrna)%3, 3))
    counts = Counter(seq)
    n = len(seq)
    shannon = -sum((c / n) * math.log2(c / n) for c in counts.values())
    gc_content = round(((counts["G"] + counts["C"]) / n) * 100, 2)
    hydrophobic = set("AILMFWV")
    hp_vec = torch.tensor([1.0 if aa in hydrophobic else -0.5 for aa in protein if aa != "*"], device=device)
    stability = round(float(torch.sigmoid(hp_vec.sum() / max(1, len(hp_vec))).item() * 100), 2) if len(hp_vec) > 0 else 0.0
    return {
        "length_bp": n,
        "gc_percent": gc_content,
        "shannon_entropy_bits": round(shannon, 4),
        "mrna": mrna[:120] + ("..." if len(mrna) > 120 else ""),
        "protein_chain": protein,
        "folding_stability_pct": stability,
        "combinatorial_space_log10": round(len(protein) * math.log10(20), 1),
        "gpu_time_ms": round((time.time() - t0) * 1000, 2)
    }

async def render_single_clip(vis_prompt: str, narration: str, lang: str, idx: int) -> str:
    raw_v, aud_v, out_v = f"_clip_{idx}_raw.mp4", f"_clip_{idx}_aud.mp3", f"_clip_{idx}_final.mp4"
    try:
        vis_en = GoogleTranslator(source='auto', target='en').translate(vis_prompt)
    except Exception:
        vis_en = vis_prompt

    has_audio = bool(narration.strip())
    dur = 5.0
    if has_audio:
        voices = {"fr": "fr-FR-HenriNeural", "ar": "ar-SA-HamedNeural", "en": "en-US-AndrewNeural"}
        await edge_tts.Communicate(narration, voices.get(lang, "ar-SA-HamedNeural")).save(aud_v)
        res = subprocess.run(["ffmpeg", "-i", aud_v], stderr=subprocess.PIPE, text=True)
        for line in res.stderr.splitlines():
            if "Duration:" in line:
                t = line.split("Duration:")[1].split(",")[0].strip().split(":")
                dur = int(t[0])*3600 + int(t[1])*60 + float(t[2]) + 0.4

    pipe = get_img_pipe()
    with torch.inference_mode():
        image = pipe(
            prompt=f"{vis_en}, 8k resolution, cinematic film still, dramatic lighting, photorealistic, sharp focus",
            num_inference_steps=4, guidance_scale=0.0, width=1024, height=576
        ).images[0]
    frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    fps = 24
    total_frames = int(dur * fps)
    h, w, _ = frame_bgr.shape
    out = cv2.VideoWriter(raw_v, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(total_frames):
        zoom = (1.0 + 0.14 * (i / max(1, total_frames))) if idx % 2 == 1 else (1.14 - 0.14 * (i / max(1, total_frames)))
        nh, nw = int(h / zoom), int(w / zoom)
        y1, x1 = (h - nh) // 2, (w - nw) // 2
        out.write(cv2.resize(frame_bgr[y1:y1+nh, x1:x1+nw], (w, h), interpolation=cv2.INTER_LINEAR))
    out.release()

    del image, frame_bgr
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    cmd = ["ffmpeg", "-y", "-i", raw_v] + (
        ["-i", aud_v, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_v]
        if has_audio else ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", out_v]
    )
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_v

@app.post("/generate_cinema_video")
async def generate_cinema_video(req: CinemaRequest):
    out_v = await render_single_clip(req.prompt, req.narration, req.lang, 1)
    return FileResponse(out_v, media_type="video/mp4", filename="richa_cinema_hd.mp4")

@app.post("/produce_full_movie")
async def produce_full_movie(req: FullMovieRequest):
    raw_parts = [s.strip() for s in re.split(r'[.!؟?\n]+', req.scenario) if len(s.strip()) > 6]
    if not raw_parts:
        raw_parts = [req.scenario.strip()]
    if len(raw_parts) > req.max_scenes:
        chunk = max(1, len(raw_parts) // req.max_scenes)
        scenes = [" ".join(raw_parts[i:i+chunk]) for i in range(0, len(raw_parts), chunk)][:req.max_scenes]
    else:
        scenes = raw_parts

    clips = []
    for idx, txt in enumerate(scenes, start=1):
        clips.append(await render_single_clip(txt, txt, req.lang, idx))

    concat_txt = "_full_movie_list.txt"
    final_movie = "richa_full_movie.mp4"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c)}'\n")

    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", final_movie], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return FileResponse(final_movie, media_type="video/mp4", filename="richa_film_complet.mp4")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
