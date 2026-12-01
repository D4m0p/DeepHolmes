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

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from dflab.app.inspeccion import ArchivoNoSoportado

log = logging.getLogger("dflab.servidor")

MAX_BYTES = 20 * 1024 * 1024
MARGEN_MULTIPART = 64 * 1024
TROZO = 1024 * 1024
VENTANA_S = 3600
PURGA_S = 60
PLAZO_CUERPO_S = 60
PLAZO_MAX_S = 600
VELOCIDAD_MIN_BPS = 65_536
SIMULTANEAS_POR_IP = 3
MAX_IPS = 10_000
MAX_CAMPO = 1024 * 1024

ENCABEZADOS = {
    b"x-content-type-options": b"nosniff",
    b"referrer-policy": b"no-referrer",
    # sin esto, Cloudflare guarda CSS/JS hasta 4 h y una actualización no se ve; no-cache = revalidar con ETag
    b"cache-control": b"no-cache",
    b"content-security-policy": (
        # cloudflareinsights: Web Analytics de Cloudflare (sin cookies), que el túnel inyecta;
        # decisión del usuario 2026-11-30, mencionada en privacidad.html
        b"default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        b"font-src https://fonts.gstatic.com; img-src 'self' data: blob:; "
        b"script-src 'self' https://static.cloudflareinsights.com; "
        b"connect-src 'self' https://cloudflareinsights.com; "
        b"frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
}

ERR_GENERICO = "Ocurrió un problema al analizar el archivo. Intente de nuevo más tarde."
ERR_GRANDE = "El archivo supera el máximo de 20 MB. Elija uno más pequeño."
ERR_COLA = "Hay muchas personas usando el detector; intente en un minuto."
ERR_LIMITE = "Desde su conexión (que puede compartir con otras personas) se alcanzó el máximo de análisis por hora. Intente de nuevo más tarde."
ERR_FORMULARIO = "No se recibió ningún archivo. Elija uno e intente de nuevo."
ERR_LENTO = "La subida tardó demasiado. Intente de nuevo con una conexión más estable."
ERR_SIMULTANEAS = "Hay varios análisis en curso desde su conexión. Espere a que terminen e intente de nuevo."
MENSAJES_HTTP = {404: "No se encontró lo que busca.", 405: "Esa acción no está permitida aquí."}


class _Excedido(Exception):
    pass


def _error(estado: int, mensaje: str) -> JSONResponse:
    return JSONResponse({"error": mensaje}, status_code=estado)


class _Proteccion:
    """ASGI puro: cabeceras de seguridad, tope de tamaño, plazo de subida y subidas por IP."""

    def __init__(self, app, plazo_cuerpo_s: float = PLAZO_CUERPO_S,
                 por_ip: int = SIMULTANEAS_POR_IP):
        self.app = app
        self.plazo = plazo_cuerpo_s
        self.por_ip = por_ip
        self.en_vuelo: dict[str, int] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        iniciada = False
        corte = None            # (estado, mensaje) si se cortó la subida

        async def enviar(msg):
            nonlocal iniciada
            if corte is not None:
                return          # el error ya salió (o saldrá): se descarta lo que el framework intente
            if msg["type"] == "http.response.start":
                iniciada = True
                extra = [(b"connection", b"close")] if analisis else []
                msg = {**msg, "headers": [*msg.get("headers", []), *ENCABEZADOS.items(), *extra]}
            await send(msg)

        entrada = receive
        ip = None
        # En esta ruta toda respuesta cierra la conexión: una rechazada no debe ocupar
        # un cupo de uvicorn quedando abierta mientras el cliente sigue enviando.
        analisis = scope["method"] == "POST" and scope["path"] == "/api/analizar"
        if analisis:
            limite = MAX_BYTES + MARGEN_MULTIPART
            declarado = dict(scope["headers"]).get(b"content-length", b"")
            if declarado.isdigit() and int(declarado) > limite:
                return await _error(413, ERR_GRANDE)(scope, receive, enviar)
            ip = _ip(Request(scope))
            if self.en_vuelo.get(ip, 0) >= self.por_ip:
                return await _error(429, ERR_SIMULTANEAS)(scope, receive, enviar)
            self.en_vuelo[ip] = self.en_vuelo.get(ip, 0) + 1
            recibido = 0
            plazo = self.plazo
            if declarado.isdigit():     # subida lenta pero legítima: plazo según el tamaño declarado
                plazo = max(plazo, min(int(declarado) / VELOCIDAD_MIN_BPS, PLAZO_MAX_S))
            fin = time.monotonic() + plazo
            completo = False

            async def entrada():    # cuenta lo leído aunque no venga Content-Length
                nonlocal recibido, corte, completo
                if completo:
                    return await receive()
                try:
                    with anyio.fail_after(max(fin - time.monotonic(), 0)):
                        msg = await receive()
                except TimeoutError:
                    corte = (408, ERR_LENTO)
                    raise _Excedido from None
                if msg["type"] == "http.request":
                    recibido += len(msg.get("body", b""))
                    if recibido > limite:
                        corte = (413, ERR_GRANDE)
                        raise _Excedido
                    completo = not msg.get("more_body", False)
                return msg

        try:
            await self.app(scope, entrada, enviar)
        except _Excedido:
            pass
        finally:
            if ip is not None:
                self.en_vuelo[ip] -= 1
                if self.en_vuelo[ip] <= 0:
                    del self.en_vuelo[ip]
        if corte is not None and not iniciada:
            estado, mensaje = corte
            corte = None
            await _error(estado, mensaje)(scope, receive, enviar)


def _tamano(n: int) -> str:
    mb = n / (1024 * 1024)
    return "<1MB" if mb < 1 else "1-5MB" if mb < 5 else "5-20MB"


def _normalizar(ip: str) -> str:
    """Quita el puerto, convierte IPv4-mapeada a IPv4 y agrupa IPv6 por /64."""
    ip = ip.strip()
    if ip.startswith("["):
        ip = ip[1:].split("]", 1)[0]
    elif ip.count(":") == 1:
        ip = ip.split(":", 1)[0]
    try:
        dir_ = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if dir_.version == 6:
        if dir_.ipv4_mapped is not None:
            return str(dir_.ipv4_mapped)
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
              cola_max: int = 4, tmp_dir: Path | None = None,
              plazo_cuerpo_s: float = PLAZO_CUERPO_S,
              simultaneas_por_ip: int = SIMULTANEAS_POR_IP) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Proteccion, plazo_cuerpo_s=plazo_cuerpo_s, por_ip=simultaneas_por_ip)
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
    async def _inesperado(request, exc):    # lo atiende un middleware externo al nuestro
        r = _error(500, ERR_GENERICO)
        r.headers["connection"] = "close"
        for k, v in ENCABEZADOS.items():
            r.headers[k.decode()] = v.decode()
        return r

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
                    if en_limite(ip):   # otras subidas pudieron agotar la cuota mientras esperaba
                        return _error(429, ERR_LIMITE)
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
            if registrado and getattr(e, "barato", False):
                devolver(ip)
            return _error(415, str(e.args[0]) if e.args else ERR_GENERICO)
        except StarletteHTTPException:
            raise
        except ClientDisconnect:
            log.info("el cliente cerró la conexión")
            return _error(400, ERR_FORMULARIO)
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

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    raiz = Path(__file__).resolve().parents[3]
    umbrales = json.loads((raiz / "config" / "umbrales.json").read_text())
    uvicorn.run(crear_app(Analizador(umbrales), web_dir=raiz / "web" / "app"),
                host="0.0.0.0", port=7860, access_log=False,
                proxy_headers=False, limit_concurrency=48, timeout_keep_alive=5)
