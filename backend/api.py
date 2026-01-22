from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
import sys

# Add backend to path
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing.engine import preprocess_image
from indices.gli import compute_gli
from indices.vari import compute_vari
from indices.exg import compute_exg, compute_exgr
from indices.tgi import compute_tgi
from indices.mgrvi import compute_mgrvi
from visualization.engine import VisualizationEngine
from analytics.processor import compute_statistics

app = FastAPI(title="AgriVision-X API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "data/uploads"
OUTPUT_DIR = "data/outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    return {"job_id": job_id, "filename": file.filename, "path": file_path}

@app.get("/process/{job_id}")
async def process_image(job_id: str, path: str):
    # 1. Preprocess
    img = preprocess_image(path)
    
    # 2. Compute Indices
    indices = {
        "GLI": compute_gli(img),
        "VARI": compute_vari(img),
        "ExG": compute_exg(img),
        "ExGR": compute_exgr(img),
        "TGI": compute_tgi(img),
        "MGRVI": compute_mgrvi(img)
    }
    
    # 3. Analytics
    stats = compute_statistics(indices)
    
    # 4. Visualizations
    viz_dir = os.path.join(OUTPUT_DIR, job_id)
    viz_engine = VisualizationEngine(viz_dir)
    plot_paths = viz_engine.generate_all_plots(img, indices, stats)
    
    return {
        "job_id": job_id,
        "statistics": stats,
        "plots": [os.path.basename(p) for p in plot_paths if p]
    }

@app.get("/plots/{job_id}/{filename}")
async def get_plot(job_id: str, filename: str):
    path = os.path.join(OUTPUT_DIR, job_id, filename)
    if os.path.exists(path):
        return FileResponse(path)
    return JSONResponse(status_code=404, content={"message": "Plot not found"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
