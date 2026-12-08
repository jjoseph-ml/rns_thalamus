from contextlib import asynccontextmanager
import logging

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from rns_net_reorg.config import ensure_data_root
from web_v2.config import Config
from web_v2.templating import templates

logger = logging.getLogger("web_v2.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Runs for both `python -m web_v2.main` and `uvicorn web_v2.main:app`
    ensure_data_root()  # fail fast with an actionable message if external data is missing
    uv_log = logging.getLogger("uvicorn.error")
    for ip in Config.lan_ipv4_addresses():
        uv_log.info("Other machines: http://%s:%s", ip, Config.PORT)
    yield

# Initialize FastAPI application
app = FastAPI(
    lifespan=lifespan,
    title="RNS ECoG Session Viewer v2",
    description="A cleanly architected ECoG session viewer.",
    version="2.0.0",
)

# Mount static files (stylesheets, local scripts, vendor libraries)
app.mount("/static", StaticFiles(directory=str(Config.APP_ROOT / "static")), name="static")

# Standard global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandle exception occurred: %s", exc)
    # Return basic error page
    return templates.TemplateResponse(
        request=request,
        name="error.html",
        context={"detail": str(exc)},
        status_code=500
    )

# Include views and api routers (to be defined next)
from web_v2.routers.views import router as views_router
from web_v2.routers.api import router as api_router
from web_v2.routers.net_reorg import router as net_reorg_router
from web_v2.routers.pipeline import router as pipeline_router

app.include_router(views_router)
app.include_router(api_router, prefix="/api")
app.include_router(net_reorg_router)
app.include_router(pipeline_router)

if __name__ == "__main__":
    uvicorn.run(
        "web_v2.main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=True,
    )
