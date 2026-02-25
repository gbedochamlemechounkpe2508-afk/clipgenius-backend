import os
import shutil
import logging
import json
import time
import requests
import uvicorn
import google.generativeai as genai

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
from typing import List, Optional, Dict, Any
from pathlib import Path
from yt_dlp import YoutubeDL

# --- CONFIGURATION INITIALE ---

# Configuration du logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Chargement des variables d'environnement (ou valeurs par défaut pour dev)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY")

# Vérification des clés API critiques
if not GEMINI_API_KEY:
    logger.warning("ATTENTION: GEMINI_API_KEY n'est pas définie.")
if not PEXELS_API_KEY:
    logger.warning("ATTENTION: PEXELS_API_KEY n'est pas définie.")

# Configuration de Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Initialisation de l'application FastAPI
app = FastAPI(
    title="Shorts AI Generator Backend",
    description="API pour générer des shorts viraux à partir de vidéos YouTube ou de fichiers locaux.",
    version="1.0.0"
)

# Configuration CORS (Autoriser tout pour le développement)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dossier temporaire pour les téléchargements
TEMP_DIR = Path("temp_downloads")
TEMP_DIR.mkdir(exist_ok=True)

# --- MODÈLES PYDANTIC (Validation des données) ---

class YoutubeURL(BaseModel):
    url: str

class VideoInfo(BaseModel):
    title: str
    duration: int
    thumbnail: str
    videoId: str
    description: Optional[str] = None

class TranscriptionSegment(BaseModel):
    time: str
    text: str

class TranscriptionResponse(BaseModel):
    transcription: List[TranscriptionSegment]
    full_text: Optional[str] = None

class ViralClip(BaseModel):
    startTime: str
    endTime: str
    viralityScore: int
    reason: str
    text: str

class ViralMomentsResponse(BaseModel):
    clips: List[ViralClip]

class Subtitle(BaseModel):
    start: float
    end: float
    text: str
    highlightWord: str

class SubtitleRequest(BaseModel):
    transcription: List[TranscriptionSegment]
    startTime: float  # En secondes (ex: 45.0)
    endTime: float    # En secondes (ex: 83.0)

class BrollVideo(BaseModel):
    url: str
    thumbnail: str
    duration: int

class BrollSuggestion(BaseModel):
    timestamp: str
    keyword: str
    reason: str
    videos: List[BrollVideo]

class BrollRequest(BaseModel):
    subtitles: List[Subtitle]

# --- FONCTIONS UTILITAIRES ---

def cleanup_file(path: Path):
    """Supprime un fichier temporaire."""
    try:
        if path.exists():
            os.remove(path)
            logger.info(f"Fichier supprimé: {path}")
    except Exception as e:
        logger.error(f"Erreur suppression fichier {path}: {e}")

def get_gemini_model(model_name="gemini-1.5-flash"):
    """Récupère une instance du modèle Gemini configuré."""
    return genai.GenerativeModel(model_name)

def seconds_to_timestamp(seconds):
    """Convertit secondes en MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"

def timestamp_to_seconds(timestamp):
    """Convertit MM:SS en secondes."""
    try:
        parts = timestamp.split(':')
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        return 0
    except:
        return 0

# --- ENDPOINTS API ---

@app.get("/api/health")
async def health_check():
    """Vérifie l'état de l'API."""
    return {"status": "ok", "version": "1.0.0", "service": "Shorts AI Backend"}

@app.post("/api/analyze-youtube", response_model=VideoInfo)
async def analyze_youtube(data: YoutubeURL):
    """
    Extrait les métadonnées d'une vidéo YouTube.
    Note: On ne télécharge pas tout de suite pour économiser la bande passante,
    on ne le fera que si l'utilisateur décide de transcrire.
    """
    try:
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'format': 'worst', # Juste pour récupérer les infos rapidement
        }
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(data.url, download=False)
            
            return VideoInfo(
                title=info.get('title', 'Unknown'),
                duration=info.get('duration', 0),
                thumbnail=info.get('thumbnail', ''),
                videoId=info.get('id', ''),
                description=info.get('description', '')[:500] # On limite la description
            )
    except Exception as e:
        logger.error(f"Erreur yt-dlp: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Impossible d'analyser la vidéo: {str(e)}")

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Sauvegarde un fichier vidéo uploadé localement."""
    try:
        file_id = f"{int(time.time())}_{file.filename}"
        file_path = TEMP_DIR / file_id
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        return {
            "fileId": str(file_path), # On retourne le chemin comme ID pour simplifier
            "filename": file.filename,
            "size": file.size
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur upload: {str(e)}")

@app.post("/api/transcribe")
async def transcribe(
    videoId: Optional[str] = Form(None),
    fileId: Optional[str] = Form(None)
):
    """
    Transcrit une vidéo (YouTube ID ou Fichier Local) via Gemini Audio.
    """
    target_path = None
    is_youtube = False

    try:
        # 1. Récupération du fichier source
        if videoId:
            is_youtube = True
            # Téléchargement audio basse qualité pour YouTube
            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': str(TEMP_DIR / f'{videoId}.%(ext)s'),
                'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'mp3',}],
                'quiet': True
            }
            with YoutubeDL(ydl_opts) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={videoId}"])
            target_path = TEMP_DIR / f"{videoId}.mp3"
            
        elif fileId:
            target_path = Path(fileId)
            if not target_path.exists():
                raise HTTPException(status_code=404, detail="Fichier non trouvé")
        else:
            raise HTTPException(status_code=400, detail="Fournir videoId ou fileId")

        # 2. Upload vers Gemini File API
        logger.info(f"Upload vers Gemini: {target_path}")
        gemini_file = genai.upload_file(path=target_path)
        
        # Attente du traitement du fichier par Google
        while gemini_file.state.name == "PROCESSING":
            time.sleep(2)
            gemini_file = genai.get_file(gemini_file.name)
            
        if gemini_file.state.name == "FAILED":
            raise HTTPException(status_code=500, detail="L'analyse du fichier par Gemini a échoué.")

        # 3. Génération de la transcription
        model = get_gemini_model("gemini-1.5-flash")
        
        prompt = """
        Tu es un expert en transcription vidéo.
        Tâche : Transcris cette vidéo/audio.
        Format de sortie : JSON.
        Structure :
        {
            "transcription": [
                {"time": "MM:SS", "text": "La phrase prononcée..."}
            ]
        }
        Règles :
        - Les timestamps doivent être précis.
        - Segmente par phrase ou groupe de souffle logique.
        - Ignore les silences ou musiques de fond.
        """

        response = model.generate_content(
            [gemini_file, prompt],
            generation_config={"response_mime_type": "application/json"}
        )
        
        # Nettoyage fichier Gemini (optionnel, Google nettoie auto après 48h, mais bonne pratique)
        # gemini_file.delete() 
        
        # Nettoyage fichier local si c'était un download YouTube
        if is_youtube and target_path.exists():
            cleanup_file(target_path)

        result = json.loads(response.text)
        return result

    except Exception as e:
        logger.error(f"Erreur transcription: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/detect-viral-moments", response_model=ViralMomentsResponse)
async def detect_viral_moments(data: dict):
    """
    Analyse la transcription pour trouver les hooks viraux.
    Attend: { "transcription": [...], "title": "..." }
    """
    try:
        transcription_text = json.dumps(data.get("transcription", []))
        title = data.get("title", "")
        
        model = get_gemini_model("gemini-1.5-flash")
        
        prompt = f"""
        Analyse cette transcription de vidéo YouTube intitulée "{title}".
        TACHE : Identifie les 3 à 5 meilleurs moments pour créer des Shorts viraux (durée idéale 30 à 60 secondes).
        
        CRITÈRES DE VIRALITÉ :
        - Début accrocheur (Hook).
        - Émotion forte ou information valeur.
        - Clôture logique.
        
        DONNÉES D'ENTRÉE :
        {transcription_text}
        
        FORMAT DE SORTIE (JSON Uniquement) :
        {{
            "clips": [
                {{
                    "startTime": "MM:SS", 
                    "endTime": "MM:SS", 
                    "viralityScore": 95, 
                    "reason": "Explication courte...", 
                    "text": "Le texte du segment..."
                }}
            ]
        }}
        """
        
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        
        return json.loads(response.text)

    except Exception as e:
        logger.error(f"Erreur viral moments: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-subtitles")
async def generate_subtitles(data: SubtitleRequest):
    """
    Reformate une portion de transcription en sous-titres style TikTok dynamiques.
    """
    try:
        # Filtrer la transcription pour ne garder que la section concernée
        relevant_segments = []
        start_sec_req = data.startTime
        end_sec_req = data.endTime
        
        for seg in data.transcription:
            seg_time = timestamp_to_seconds(seg.time)
            # On prend un peu large pour donner du contexte à l'IA
            if start_sec_req - 5 <= seg_time <= end_sec_req + 5:
                relevant_segments.append(seg.dict())

        input_json = json.dumps(relevant_segments)

        model = get_gemini_model("gemini-1.5-flash")
        
        prompt = f"""
        Agis comme un éditeur vidéo pour TikTok/Reels.
        TACHE : Reformate ce texte pour des sous-titres dynamiques.
        CONTEXTE TEMPOREL CIBLE : De {start_sec_req} secondes à {end_sec_req} secondes.
        
        RÈGLES :
        1. Chaque segment doit être court (3-4 mots maximum) pour un rythme rapide.
        2. "highlightWord" est le mot clé le plus important du segment (pour le mettre en couleur).
        3. Recalcule les timestamps approximatifs (start/end en secondes) basés sur la lecture naturelle.
        
        ENTRÉE :
        {input_json}
        
        SORTIE JSON :
        {{
            "subtitles": [
                {{"start": 45.5, "end": 46.2, "text": "Voici le secret", "highlightWord": "secret"}},
                ...
            ]
        }}
        """
        
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        
        return json.loads(response.text)

    except Exception as e:
        logger.error(f"Erreur subtitles: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/suggest-brolls")
async def suggest_brolls(data: BrollRequest):
    """
    Suggère et recherche des B-rolls (vidéos d'illustration) via Pexels.
    """
    try:
        if not Pexels_API_KEY:
             raise HTTPException(status_code=503, detail="Pexels API Key manquante")

        # 1. Analyser le texte pour extraire des mots-clés visuels via Gemini
        full_text = " ".join([s.text for s in data.subtitles])
        
        model = get_gemini_model("gemini-1.5-flash")
        prompt = f"""
        Analyse ce script de vidéo Short : "{full_text}"
        TACHE : Suggère 3 à 5 concepts visuels (B-rolls) pour illustrer ce propos.
        Pour chaque concept, donne un mot-clé de recherche en ANGLAIS (pour banque d'image).
        Associe un timestamp approximatif du script où ce B-roll irait bien.
        
        SORTIE JSON :
        [
            {{"keyword": "busy city street", "timestamp": "00:05", "reason": "Illustre le stress"}},
            ...
        ]
        """
        
        ai_response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        suggestions_list = json.loads(ai_response.text)
        
        # 2. Rechercher sur Pexels pour chaque mot-clé
        final_results = []
        headers = {"Authorization": PEXELS_API_KEY}
        
        for item in suggestions_list:
            keyword = item['keyword']
            url = f"https://api.pexels.com/videos/search?query={keyword}&per_page=3&orientation=portrait"
            
            try:
                r = requests.get(url, headers=headers, timeout=5)
                if r.status_code == 200:
                    pexels_data = r.json()
                    videos = []
                    for v in pexels_data.get('videos', []):
                        # Trouver la meilleure qualité vidéo (sd ou hd)
                        video_files = v.get('video_files', [])
                        # Tri simple pour éviter les fichiers trop lourds (ex: prendre le premier en mp4)
                        valid_file = next((vf for vf in video_files if vf['file_type'] == 'video/mp4'), None)
                        
                        if valid_file:
                            videos.append(BrollVideo(
                                url=valid_file['link'],
                                thumbnail=v['image'],
                                duration=v['duration']
                            ))
                    
                    final_results.append(BrollSuggestion(
                        timestamp=item['timestamp'],
                        keyword=keyword,
                        reason=item['reason'],
                        videos=videos
                    ))
            except Exception as px_err:
                logger.error(f"Erreur Pexels pour {keyword}: {px_err}")
                continue

        return {"suggestions": final_results}

    except Exception as e:
        logger.error(f"Erreur B-roll: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Lancement local (si exécuté directement)
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
