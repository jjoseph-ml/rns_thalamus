"""Pipeline runner page and job-control API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from web_v2.dependencies import get_ecog_repo, get_patient_repo
from web_v2.pipeline_jobs import (
    JobBusyError,
    JobIdleError,
    PipelineJobError,
    STEP_BY_ID,
    cancel_job,
    inspect_outputs,
    job_logs,
    job_status,
    list_table_steps,
    python_info,
    start_job,
)
from web_v2.templating import templates

router = APIRouter()


class RunRequest(BaseModel):
    patient_id: str = ""
    step_id: str = Field(..., min_length=1)
    overwrite: bool = False
    allow_non_thalamic: bool = False


@router.get("/pipeline", response_class=HTMLResponse)
async def pipeline_page(
    request: Request,
    patient_id: str = Query(default=""),
    localization: str | None = Query(default=None),
    ecog_repo=Depends(get_ecog_repo),
    patient_repo=Depends(get_patient_repo),
):
    patient_ids = list(ecog_repo.list_patient_ids())
    ids_with_data = set(patient_ids)
    try:
        records = patient_repo.list_patients(ids_with_data=ids_with_data)
    except Exception:
        records = []
        for pid in sorted(ids_with_data):
            records.append({
                "patient_id": pid,
                "localization": None,
            })

    loc_by_id = {}
    for rec in records:
        pid = str(rec.get("patient_id") or "").strip()
        if pid:
            loc_by_id[pid] = rec.get("localization")

    unique_localizations = sorted({
        part.strip()
        for pid in patient_ids
        if loc_by_id.get(pid) and str(loc_by_id[pid]).strip()
        for part in str(loc_by_id[pid]).split("+")
        if part.strip()
    })

    localization_filter = (localization or "").strip().lower()
    if not localization_filter:
        localization_filter = "thalamic"

    if localization_filter != "all":
        filtered = []
        for pid in patient_ids:
            loc = loc_by_id.get(pid)
            loc_text = str(loc).strip().lower() if loc else ""
            if localization_filter == "none":
                if not loc_text:
                    filtered.append(pid)
            elif localization_filter in {part.strip() for part in loc_text.split("+") if part.strip()}:
                filtered.append(pid)
        patients = filtered
    else:
        patients = patient_ids

    requested = patient_id.strip()
    selected_patient_id = requested if requested in patients else ""
    return templates.TemplateResponse(
        request=request,
        name="pipeline_runner.html",
        context={
            "patients": patients,
            "selected_patient_id": selected_patient_id,
            "localization_filter": localization_filter,
            "unique_localizations": unique_localizations,
            "steps": list_table_steps(),
            "python_info": python_info(),
        },
    )


@router.get("/api/pipeline/status")
def pipeline_status():
    return job_status()


@router.get("/api/pipeline/logs")
def pipeline_logs(since: int = Query(default=0, ge=0)):
    return job_logs(since=since)


@router.get("/api/pipeline/outputs")
def pipeline_outputs(
    patient_id: str = Query(..., min_length=1),
    ecog_repo=Depends(get_ecog_repo),
):
    cleaned = patient_id.strip()
    if cleaned not in ecog_repo.list_patient_ids():
        raise HTTPException(status_code=404, detail="Unknown patient")
    try:
        return {"patient_id": cleaned, "steps": inspect_outputs(cleaned)}
    except PipelineJobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/pipeline/run")
def pipeline_run(body: RunRequest, ecog_repo=Depends(get_ecog_repo)):
    spec = STEP_BY_ID.get(body.step_id)
    if spec is None:
        raise HTTPException(status_code=400, detail=f"Unknown step: {body.step_id}")
    patient_id = ""
    if not spec.cohort_only:
        cleaned = body.patient_id.strip()
        if cleaned not in ecog_repo.list_patient_ids():
            raise HTTPException(status_code=400, detail="Unknown patient")
        patient_id = cleaned
    try:
        job = start_job(
            step_id=body.step_id,
            patient_id=patient_id,
            overwrite=body.overwrite,
            allow_non_thalamic=body.allow_non_thalamic,
        )
    except JobBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PipelineJobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "job": job, **python_info()}


@router.post("/api/pipeline/cancel")
def pipeline_cancel():
    try:
        return cancel_job()
    except JobIdleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PipelineJobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
