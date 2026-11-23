"""Servidor web del detector: un solo endpoint de análisis y los estáticos de `web/app`.

Es un servicio público y anónimo: no se guarda el archivo (el temporal se borra siempre),
no se registra el nombre ni la IP, y al cliente nunca le llega el texto de una excepción.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import tempfile
import time
from collections import OrderedDict, deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from dflab.app.inspeccion import ArchivoNoSoportado

log = logging.getLogger("dflab.servidor")

MAX_BYTES = 20 * 1024 * 1024
MARGEN_MULTIPART = 64 * 1024
TROZO = 1024 * 1024
VENTANA_S = 3600
PURGA_S = 60
MAX_IPS = 10_000
MAX_CAMPO = 1024 * 1024

ENCABEZADOS = {
    b"x-content-type-options": b"nosniff",
    b"referrer-policy": b"no-referrer",
    b"content-security-policy": (
        b"default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        b"font-src https://fonts.gstatic.com; img-src 'self' data: blob:; "
        b"connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
}

ERR_GENERICO = "Ocurrió un problema al analizar el archivo. Intente de nuevo más tarde."
ERR_GRANDE = "El archivo supera el máximo de 20 MB. Elija uno más pequeño."
ERR_COLA = "Hay muchas personas usando el detector; intente en un minuto"
ERR_LIMITE = "Llegó al máximo de análisis permitidos por hora. Intente de nuevo más tarde."
ERR_FORMULARIO = "No se recibió ningún archivo. Elija uno e intente de nuevo."
MENSAJES_HTTP = {404: "No se encontró lo que busca.", 405: "Esa acción no está permitida aquí."}


class _Excedido(Exception):
    pass


def _error(estado: int, mensaje: str) -> JSONResponse:
    return JSONResponse({"error": mensaje}, status_code=estado)


class _Proteccion:
    """ASGI puro: cabeceras de seguridad y tope de tamaño antes de analizar el cuerpo."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        iniciada = False
        excedido = False

        async def enviar(msg):
            nonlocal iniciada
            if excedido:
                return          # el 413 ya salió (o saldrá): se descarta lo que el framework intente
            if msg["type"] == "http.response.start":
                iniciada = True
                msg = {**msg, "headers": [*msg.get("headers", []), *ENCABEZADOS.items()]}
            await send(msg)

        entrada = receive
        if scope["method"] == "POST" and scope["path"] == "/api/analizar":
            limite = MAX_BYTES + MARGEN_MULTIPART
            declarado = dict(scope["headers"]).get(b"content-length", b"")
            if declarado.isdigit() and int(declarado) > limite:
                return await _error(413, ERR_GRANDE)(scope, receive, enviar)
            recibido = 0

            async def entrada():    # cuenta lo leído aunque no venga Content-Length
                nonlocal recibido, excedido
                msg = await receive()
                if msg["type"] == "http.request":
                    recibido += len(msg.get("body", b""))
                    if recibido > limite:
                        excedido = True
                        raise _Excedido
                return msg

        try:
            await self.app(scope, entrada, enviar)
        except _Excedido:
            pass
        if excedido and not iniciada:
            excedido = False
            await _error(413, ERR_GRANDE)(scope, receive, enviar)


def _tamano(n: int) -> str:
    mb = n / (1024 * 1024)
    return "<1MB" if mb < 1 else "1-5MB" if mb < 5 else "5-20MB"


def _normalizar(ip: str) -> str:
    """IPv6 se agrupa por /64: un solo usuario controla todo ese rango."""
    try:
        dir_ = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if dir_.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return ip


def _ip(request: Request) -> str:
    """Solo se confía en X-Forwarded-For si se declara cuántos proxies propios hay delante.

    Los elementos de la izquierda los escribe el cliente; el N-ésimo desde la derecha
    es el que agregó el proxy más externo de confianza.
    """
    try:
        n = int(os.environ.get("DFLAB_PROXIES_CONFIABLES", "0"))
    except ValueError:
        n = 0
    if n >= 1:
        crudo = ",".join(request.headers.getlist("x-forwarded-for"))
        partes = [p.strip() for p in crudo.split(",") if p.strip()]
        if len(partes) >= n:
            return _normalizar(partes[-n])
    return _normalizar(request.client.host if request.client else "desconocido")


def crear_app(analizador, web_dir: Path = Path("web/app"), por_hora: int = 10,
              cola_max: int = 4, tmp_dir: Path | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Proteccion)
    app.state.visitas = OrderedDict()   # ip -> instantes (monotonic) de la última hora, LRU
    app.state.pendientes = 0            # en análisis + esperando turno
    turno = asyncio.Semaphore(1)
    ultima_purga = time.monotonic()

    def _purgar(ahora: float) -> None:
        nonlocal ultima_purga
        if ahora - ultima_purga < PURGA_S:
            return
        ultima_purga = ahora
        visitas = app.state.visitas
        for k in [k for k, v in visitas.items() if not v or ahora - v[-1] >= VENTANA_S]:
            del visitas[k]

    def en_limite(ip: str) -> bool:
        ahora = time.monotonic()
        _purgar(ahora)
        q = app.state.visitas.get(ip)
        if q is None:
            return False
        while q and ahora - q[0] >= VENTANA_S:
            q.popleft()
        return len(q) >= por_hora

    def registrar(ip: str) -> None:
        visitas = app.state.visitas
        q = visitas.get(ip)
        if q is None:
            while len(visitas) >= MAX_IPS:
                visitas.popitem(last=False)     # el almacén tiene tope: sale la menos reciente
            q = visitas[ip] = deque()
        visitas.move_to_end(ip)
        q.append(time.monotonic())

    def devolver(ip: str) -> None:
        q = app.state.visitas.get(ip)
        if q:
            q.pop()

    @app.exception_handler(RequestValidationError)
    async def _formulario(request, exc):
        return _error(400, ERR_FORMULARIO)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request, exc):
        return _error(exc.status_code, MENSAJES_HTTP.get(
            exc.status_code, ERR_FORMULARIO if exc.status_code == 400 else ERR_GENERICO))

    @app.exception_handler(Exception)
    async def _inesperado(request, exc):
        return _error(500, ERR_GENERICO)

    @app.post("/api/analizar")
    async def analizar(request: Request):
        ip = _ip(request)
        if en_limite(ip):       # antes de leer el cuerpo
            return _error(429, ERR_LIMITE)
        form = None
        ruta = None
        registrado = False
        try:
            form = await request.form(max_files=1, max_fields=1, max_part_size=MAX_CAMPO)
            archivo = form.get("archivo")
            if not isinstance(archivo, StarletteUploadFile):
                return _error(400, ERR_FORMULARIO)
            if app.state.pendientes >= cola_max:
                return _error(503, ERR_COLA)
            app.state.pendientes += 1
            try:
                with tempfile.NamedTemporaryFile(dir=tmp_dir, delete=False) as f:
                    ruta = Path(f.name)
                    total = 0
                    while trozo := await archivo.read(TROZO):
                        total += len(trozo)
                        if total > MAX_BYTES:
                            return _error(413, ERR_GRANDE)
                        await run_in_threadpool(f.write, trozo)
                if await request.is_disconnected():
                    return _error(400, ERR_FORMULARIO)
                async with turno:
                    if await request.is_disconnected():
                        return _error(400, ERR_FORMULARIO)
                    registrar(ip)
                    registrado = True
                    resultado = await run_in_threadpool(analizador.analizar, ruta)
            finally:
                app.state.pendientes -= 1
            datos = resultado.a_dict()
            log.info("analisis pista=%s tamano=%s veredicto=%s segundos=%s",
                     datos.get("pista"), _tamano(total), datos.get("veredicto"),
                     datos.get("segundos"))
            return datos
        except _Excedido:
            raise
        except ArchivoNoSoportado as e:
            if registrado:
                devolver(ip)
            return _error(415, str(e.args[0]) if e.args else ERR_GENERICO)
        except StarletteHTTPException:
            raise
        except Exception as e:      # noqa: BLE001 - nada del error llega al cliente ni al log
            log.error("fallo el analisis (%s)", type(e).__name__)
            return _error(500, ERR_GENERICO)
        finally:
            if form is not None:
                await form.close()
            if ruta is not None:
                ruta.unlink(missing_ok=True)

    if Path(web_dir).is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


if __name__ == "__main__":
    import json

    import uvicorn

    from dflab.app.analizador import Analizador

    raiz = Path(__file__).resolve().parents[3]
    umbrales = json.loads((raiz / "config" / "umbrales.json").read_text())
    uvicorn.run(crear_app(Analizador(umbrales), web_dir=raiz / "web" / "app"),
                host="0.0.0.0", port=7860, access_log=False,
                proxy_headers=False, limit_concurrency=48, timeout_keep_alive=5)
