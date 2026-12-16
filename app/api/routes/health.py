from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response, status

from app.api.deps import ContainerDep
from app.db.session import ping_database

router = APIRouter(tags=["system"])


@router.get("/healthz", summary="Liveness and dependency health")
async def healthz(response: Response, container: ContainerDep) -> dict[str, Any]:
    components = {
        "database": await ping_database(container.engine),
        "vector_store": await container.vector_store.health(),
        "redis": await container.memory.ping(),
    }
    healthy = all(components.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if healthy else "degraded",
        "environment": container.settings.environment,
        "components": components,
    }
