import gc
import os
import shutil
import tempfile
from typing import List
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import fitz  # PyMuPDF
from pdf2docx import Converter
from pypdf import PdfWriter
from rapidocr_onnxruntime import RapidOCR
import numpy as np
from PIL import Image

app = FastAPI(
    title="PDF Tool API Backend",
    description="API completa para procesamiento de PDFs (OCR, Unión, Compresión y Conversión)",
    version="1.0",
    docs_url=None,
    redoc_url=None,
)

# Configurar CORS para permitir peticiones desde Flutter Web y otros clientes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variable global para el motor OCR (Lazy Loading para evitar OOM al arrancar)
_ocr_engine = None

def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def limpiar_directorio_temporal(temp_dir: str):
    """Función de fondo para eliminar la carpeta temporal de manera segura y liberar memoria."""
    shutil.rmtree(temp_dir, ignore_errors=True)
    gc.collect()


# ==========================================
# 1. ENDPOINT: OCR CON FILTRO INTELIGENTE (Ahorro de RAM)
# ==========================================
@app.post("/api/ocr")
async def procesar_ocr(file: UploadFile = File(...)):
    temp_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_dir, file.filename)

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        doc = fitz.open(input_path)
        
        # PASO 1: Verificar si el PDF ya tiene texto nativo incrustado
        # Esto evita cargar el modelo de IA y ahorra memoria RAM en Render
        tiene_texto_nativo = False
        texto_nativo_total = []
        
        for i, page in enumerate(doc):
            txt = page.get_text().strip()
            if len(txt) > 30:  # Si la página contiene texto legible nativo
                tiene_texto_nativo = True
                if len(doc) > 1:
                    texto_nativo_total.append(f"--- Página {i + 1} ---")
                texto_nativo_total.append(txt)

        if tiene_texto_nativo:
            doc.close()
            return {"success": True, "text": "\n\n".join(texto_nativo_total)}

        # PASO 2: Si el PDF es una imagen escaneada pura, usamos RapidOCR de forma perezosa
        texto_acumulado = []
        ocr_engine = get_ocr_engine() 

        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=150)  # DPI seguro para 512MB RAM
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img_np = np.array(img)

            result, _ = ocr_engine(img_np)
            if not result:
                continue

            if len(doc) > 1:
                texto_acumulado.append(f"--- Página {i + 1} ---")

            lineas_validas = []
            for line in result:
                box, text, conf = line
                if not text or len(text.strip()) == 0:
                    continue
                
                text = text.strip()
                x_coords = [pt[0] for pt in box]
                y_coords = [pt[1] for pt in box]
                
                lineas_validas.append({
                    'y': min(y_coords),
                    'x': min(x_coords),
                    'text': text
                })

            lineas_validas.sort(key=lambda item: (item['y'] // 15, item['x']))
            texto_pagina = [item['text'] for item in lineas_validas]
            texto_acumulado.append(" ".join(texto_pagina))

        doc.close()
        texto_final = "\n\n".join(texto_acumulado)
        return {"success": True, "text": texto_final}

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error ejecutando OCR: {str(e)}"
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        gc.collect()


# ==========================================
# 2. ENDPOINT: UNIR MÚLTIPLES PDFs
# ==========================================
@app.post("/api/merge")
async def unir_pdfs(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "merged.pdf")

    try:
        merger = PdfWriter()
        for file in files:
            temp_file_path = os.path.join(temp_dir, file.filename)
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            merger.append(temp_file_path)

        merger.write(output_path)
        merger.close()

        background_tasks.add_task(limpiar_directorio_temporal, temp_dir)

        return FileResponse(
            output_path,
            media_type="application/pdf",
            filename="documento_unido.pdf",
        )
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"Error al unir PDFs: {str(e)}"
        )


# ==========================================
# 3. ENDPOINT: COMPRIMIR PDF
# ==========================================
@app.post("/api/compress")
async def comprimir_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...), 
    nivel: str = Form("media")
):
    temp_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_dir, file.filename)
    output_path = os.path.join(temp_dir, "compressed.pdf")

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        doc = fitz.open(input_path)

        if nivel == "ligera":
            doc.save(output_path, garbage=2, deflate=True)
        elif nivel == "alta":
            doc.save(
                output_path,
                garbage=4,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
                clean=True,
            )
        else:
            doc.save(
                output_path,
                garbage=4,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
            )

        doc.close()

        background_tasks.add_task(limpiar_directorio_temporal, temp_dir)

        return FileResponse(
            output_path,
            media_type="application/pdf",
            filename="pdf_comprimido.pdf",
        )
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"Error al comprimir PDF: {str(e)}"
        )


# ==========================================
# 4. ENDPOINT: CONVERTIR PDF A WORD (.docx)
# ==========================================
@app.post("/api/to-word")
async def pdf_a_word(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    temp_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_dir, file.filename)
    output_path = os.path.join(temp_dir, "converted.docx")

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cv = Converter(input_path)
        cv.convert(output_path, start=0, end=None)
        cv.close()

        background_tasks.add_task(limpiar_directorio_temporal, temp_dir)

        return FileResponse(
            output_path,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename="documento_convertido.docx",
        )
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"Error al convertir a Word: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend:app", host="0.0.0.0", port=port)