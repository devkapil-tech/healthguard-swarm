"""Image and text analysis endpoints powered by JEPA and DeepSeek-R1."""

from __future__ import annotations

import base64
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from core.models import (
    ImageAnalysisRequest,
    ImageAnalysisResult,
    TextAnalysisRequest,
    TextAnalysisResult,
)

router = APIRouter(prefix="/analyze", tags=["analysis"])


@router.post("/image", response_model=ImageAnalysisResult)
async def analyze_image(request: ImageAnalysisRequest) -> ImageAnalysisResult:
    """
    Analyze an image using JEPA ViT-H for health-related anomalies.

    Accepts either an image URL or base64-encoded image data.
    Analysis types:
    - medical: X-ray, CT scan, pathology image analysis
    - satellite: Sentinel-2 or other satellite imagery
    - general: Generic anomaly detection
    """
    from ml.jepa_analyzer import JEPAAnalyzer

    if not request.image_url and not request.image_base64:
        raise HTTPException(status_code=422, detail="Provide either image_url or image_base64")

    analyzer = JEPAAnalyzer()
    await analyzer.initialize()

    try:
        if request.image_base64:
            image_bytes = base64.b64decode(request.image_base64)
            result = analyzer.analyze_bytes(image_bytes, analysis_type=request.analysis_type)
        else:
            # Fetch image from URL
            import httpx
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(request.image_url)
                resp.raise_for_status()
                image_bytes = resp.content
            result = analyzer.analyze_bytes(image_bytes, analysis_type=request.analysis_type)

        return ImageAnalysisResult(
            anomalies_detected=result.get("anomaly_score", 0.0) > 0.3,
            anomaly_score=result.get("anomaly_score", 0.0),
            features=result.get("features", []),
            description=", ".join(result.get("features", [])) or "No significant anomalies detected",
            confidence=result.get("anomaly_score", 0.0),
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(exc)}")


@router.post("/image/upload", response_model=ImageAnalysisResult)
async def analyze_image_upload(
    file: UploadFile = File(...),
    analysis_type: str = "general",
) -> ImageAnalysisResult:
    """
    Analyze an uploaded image file using JEPA ViT-H.

    Supports JPEG, PNG, TIFF formats.
    """
    from ml.jepa_analyzer import JEPAAnalyzer

    allowed_types = {"image/jpeg", "image/png", "image/tiff", "image/tif"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. Allowed: {allowed_types}",
        )

    analyzer = JEPAAnalyzer()
    await analyzer.initialize()

    image_bytes = await file.read()
    result = analyzer.analyze_bytes(image_bytes, analysis_type=analysis_type)

    return ImageAnalysisResult(
        anomalies_detected=result.get("anomaly_score", 0.0) > 0.3,
        anomaly_score=result.get("anomaly_score", 0.0),
        features=result.get("features", []),
        description=", ".join(result.get("features", [])) or "No significant anomalies detected",
        confidence=result.get("anomaly_score", 0.0),
    )


@router.post("/text", response_model=TextAnalysisResult)
async def analyze_text(request: TextAnalysisRequest) -> TextAnalysisResult:
    """
    Analyze text for outbreak signals using DeepSeek-R1 reasoning.

    Tasks:
    - classify: Classify text as outbreak signal (yes/no + severity)
    - extract_signals: Extract structured outbreak signals from text
    - summarize: Summarize long epidemiological reports
    - risk_assess: Assess public health risk described in text
    """
    from ml.reasoning import DeepSeekReasoner

    reasoner = DeepSeekReasoner()
    await reasoner.initialize()

    task_prompts = {
        "classify": f"Classify this text as an outbreak signal. Is it a genuine health threat? Rate severity 0-1.\n\nText: {request.text}",
        "extract_signals": f"Extract all disease outbreak signals from this text. List: disease, location, date, severity.\n\nText: {request.text}",
        "summarize": f"Summarize this epidemiological text in 3 bullet points for a public health official.\n\nText: {request.text}",
        "risk_assess": f"Assess the public health risk described. Rate 0-1 and explain key factors.\n\nContext: {request.context}\n\nText: {request.text}",
    }

    prompt = task_prompts.get(request.task, task_prompts["classify"])
    reasoning_output = reasoner.reason(prompt)

    # Extract confidence estimate from reasoning output
    import re
    confidence = 0.5
    conf_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:/\s*1\.0?|%|confidence)", reasoning_output, re.IGNORECASE)
    if conf_match:
        val = float(conf_match.group(1))
        confidence = val / 100 if val > 1 else val

    return TextAnalysisResult(
        task=request.task,
        result=reasoning_output,
        confidence=round(confidence, 3),
        reasoning=reasoning_output[:500],
    )
