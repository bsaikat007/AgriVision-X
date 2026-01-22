# AgriVision-X: Automated RGB Image Vegetation Analytics

## Overview
AgriVision-X is a full-stack automated image processing platform that ingests any RGB image (drone, mobile, satellite, field camera) and computes multiple vegetation indices.

## Core Indices
1. **GLI** - Green Leaf Index
2. **VARI** - Visible Atmospherically Resistant Index
3. **ExG / ExGR** - Excess Green
4. **TGI** - Triangular Greenness Index
5. **MGRVI** - Modified Green Red Vegetation Index

## Setup
### Backend
```bash
cd backend
pip install fastapi uvicorn numpy opencv-python matplotlib seaborn pandas
python3 api.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Usage
1. Drag and drop an RGB image.
2. Click "Start Analytics".
3. View 20+ scientific visualizations and statistics.
