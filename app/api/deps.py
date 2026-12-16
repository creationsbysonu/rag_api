from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.container import Container


def get_container(request: Request) -> Container:
    container: Container | None = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - lifespan always sets this
        raise RuntimeError("Application container is not initialised.")
    return container


ContainerDep = Annotated[Container, Depends(get_container)]
