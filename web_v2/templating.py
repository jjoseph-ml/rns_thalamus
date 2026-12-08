from fastapi import Request
from fastapi.templating import Jinja2Templates

from web_v2.config import Config


def _portal_context(_request: Request) -> dict[str, str]:
    return {"portal_url": Config.PORTAL_URL}


templates = Jinja2Templates(
    directory=str(Config.APP_ROOT / "templates"),
    context_processors=[_portal_context],
)
