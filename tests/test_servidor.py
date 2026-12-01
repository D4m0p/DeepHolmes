import io
import logging
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dflab.app.analizador import Resultado
from dflab.app.inspeccion import ArchivoNoSoportado
from dflab.app.servidor import MAX_BYTES, crear_app

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100
GENERICO = {"error": "Ocurrió un problema al analizar el archivo. Intente de nuevo más tarde."}


class Falso:
    """Analizador falso: registra las rutas y puede bloquear, fallar o rechazar."""

    def __init__(self, fallo=None, bloqueo=None):
        self.fallo = fallo
        self.bloqueo = bloqueo
        self.entro = threading.Semaphore(0)
        self.rutas = []

    def analizar(self, ruta: Path) -> Resultado:
        self.rutas.append(ruta)
        self.entro.release()
        if self.bloqueo is not None:
            self.bloqueo.wait(10)
        if self.fallo is not None:
            raise self.fallo
        return Resultado("real", "Parece real", "imagen", False, [], "consejo", 0.1)


@pytest.fixture
def web(tmp_path):
    d = tmp_path / "web"
    d.mkdir()
    (d / "index.html").write_text("<h1>hola</h1>")
    return d


def hacer(tmp_path, web, analizador=None, **kw):
    tmp = tmp_path / "tmp"
    tmp.mkdir(exist_ok=True)
    analizador = analizador or Falso()
    return crear_app(analizador, web_dir=web, tmp_dir=tmp, **kw), analizador, tmp


def subir(c, datos=PNG, nombre="foto.png", **kw):
    return c.post("/api/analizar", files={"archivo": (nombre, datos, "image/png")}, **kw)


def test_ok(tmp_path, web):
    app, _, _ = hacer(tmp_path, web)
    r = subir(TestClient(app))
    assert r.status_code == 200
    assert r.json()["veredicto"] == "real"


def test_grande_por_encabezado(tmp_path, web):
    app, an, _ = hacer(tmp_path, web)
    r = subir(TestClient(app), b"0" * (21 * 1024 * 1024))
    assert r.status_code == 413
    assert "error" in r.json()
    assert an.rutas == []


def test_grande_se_corta_al_copiar(tmp_path, web):
    # Cabe en el margen del encabezado pero el archivo pasa de 20 MB.
    app, an, tmp = hacer(tmp_path, web)
    r = subir(TestClient(app), b"0" * (MAX_BYTES + 1024))
    assert r.status_code == 413
    assert an.rutas == []
    assert list(tmp.iterdir()) == []


def test_grande_sin_content_length(tmp_path, web):
    app, an, _ = hacer(tmp_path, web)
    cuerpo = (b"--B\r\nContent-Disposition: form-data; name=\"archivo\"; filename=\"a.png\"\r\n\r\n"
              + b"0" * (MAX_BYTES + 200 * 1024) + b"\r\n--B--\r\n")

    def trozos():
        for i in range(0, len(cuerpo), 65536):
            yield cuerpo[i:i + 65536]

    r = TestClient(app).post("/api/analizar", content=trozos(),
                             headers={"content-type": "multipart/form-data; boundary=B"})
    assert r.status_code == 413
    assert an.rutas == []


def test_no_soportado(tmp_path, web):
    an = Falso(fallo=ArchivoNoSoportado("Este tipo de archivo no se puede analizar."))
    app, _, tmp = hacer(tmp_path, web, an)
    r = subir(TestClient(app), b"%PDF-1.4", "x.pdf")
    assert r.status_code == 415
    assert r.json() == {"error": "Este tipo de archivo no se puede analizar."}
    assert list(tmp.iterdir()) == []


def test_temporal_borrado_y_error_generico(tmp_path, web):
    an = Falso(fallo=RuntimeError("fallo en /home/secreto/modelo.onnx"))
    app, _, tmp = hacer(tmp_path, web, an)
    r = subir(TestClient(app, raise_server_exceptions=False))
    assert r.status_code == 500
    assert r.json() == GENERICO
    assert "secreto" not in r.text
    assert len(an.rutas) == 1
    assert list(tmp.iterdir()) == []


def test_temporal_borrado_en_exito(tmp_path, web):
    app, an, tmp = hacer(tmp_path, web)
    subir(TestClient(app))
    assert len(an.rutas) == 1
    assert list(tmp.iterdir()) == []


def test_cola_llena(tmp_path, web):
    libre = threading.Event()
    an = Falso(bloqueo=libre)
    app, _, _ = hacer(tmp_path, web, an, por_hora=100, cola_max=4,
                  simultaneas_por_ip=10)
    resultados = []
    with TestClient(app) as c:
        hilos = [threading.Thread(target=lambda: resultados.append(subir(c).status_code))
                 for _ in range(4)]
        for h in hilos:
            h.start()
        an.entro.acquire(timeout=10)       # el primero ya está analizando
        # esperar a que los otros tres estén en cola
        for _ in range(100):
            if app.state.pendientes == 4:
                break
            threading.Event().wait(0.05)
        r = subir(c)
        libre.set()
        assert r.status_code == 503
        assert r.json() == {"error": "Hay muchas personas usando el detector; intente en un minuto."}
        for h in hilos:
            h.join(10)
    assert sorted(resultados) == [200] * 4


def test_limite_ip(tmp_path, web):
    app, _, _ = hacer(tmp_path, web, por_hora=2)
    c = TestClient(app)
    assert subir(c).status_code == 200
    assert subir(c).status_code == 200
    r = subir(c)
    assert r.status_code == 429
    assert "error" in r.json()


def test_limite_ip_ignora_xff_por_defecto(tmp_path, web, monkeypatch):
    monkeypatch.delenv("DFLAB_PROXIES_CONFIABLES", raising=False)
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_limite_ip_con_proxy_confiable(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    # El último elemento lo agregó el proxy; lo anterior lo controla el cliente.
    assert subir(c, headers={"X-Forwarded-For": "9.9.9.9, 7.7.7.7"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "8.8.8.8, 7.7.7.7"}).status_code == 429
    assert subir(c, headers={"X-Forwarded-For": "8.8.8.8, 6.6.6.6"}).status_code == 200


def test_proxy_confiable_n2(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "2")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c, headers={"X-Forwarded-For": "a, 5.5.5.5, 7.7.7.7"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "b, 5.5.5.5, 6.6.6.6"}).status_code == 429


def test_proxy_confiable_sin_encabezado_usa_cliente(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c).status_code == 200
    assert subir(c).status_code == 429


def test_limite_no_crece(tmp_path, web, monkeypatch):
    import dflab.app.servidor as s
    t = [1000.0]
    monkeypatch.setattr(s.time, "monotonic", lambda: t[0])
    app, _, _ = hacer(tmp_path, web, por_hora=5)
    c = TestClient(app)
    subir(c)
    assert len(app.state.visitas) == 1
    t[0] += 3700
    subir(c)
    assert sum(len(v) for v in app.state.visitas.values()) == 1


def test_log_sin_nombre_ni_ip(tmp_path, web, caplog):
    app, _, _ = hacer(tmp_path, web)
    with caplog.at_level(logging.DEBUG):
        subir(TestClient(app), nombre="secreto-juan.png")
        subir(TestClient(app, raise_server_exceptions=False), nombre="secreto-juan.png")
    assert "secreto-juan" not in caplog.text
    assert "testclient" not in caplog.text
    assert "veredicto=real" in caplog.text


def test_log_error_sin_texto_de_excepcion(tmp_path, web, caplog):
    an = Falso(fallo=RuntimeError("detalle-interno"))
    app, _, _ = hacer(tmp_path, web, an)
    with caplog.at_level(logging.DEBUG):
        subir(TestClient(app, raise_server_exceptions=False))
    assert "detalle-interno" not in caplog.text


def test_estaticos_y_cabeceras(tmp_path, web):
    app, _, _ = hacer(tmp_path, web)
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200 and "hola" in r.text
    for resp in (r, subir(c), c.get("/no-existe")):
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["referrer-policy"] == "no-referrer"
        assert resp.headers["cache-control"] == "no-cache"
        csp = resp.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
        assert "script-src 'self' https://static.cloudflareinsights.com;" in csp
        assert "'unsafe-inline'" not in csp


def test_sin_web_dir(tmp_path):
    app, _, _ = hacer(tmp_path, tmp_path / "no-existe")
    assert TestClient(app).get("/").status_code == 404


def test_429_sin_leer_el_cuerpo(tmp_path, web, monkeypatch):
    from starlette.requests import Request
    app, an, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c).status_code == 200
    llamadas = []
    original = Request.form

    async def espia(self, *a, **k):
        llamadas.append(1)
        return await original(self, *a, **k)

    monkeypatch.setattr(Request, "form", espia)
    assert subir(c).status_code == 429
    assert llamadas == []


def test_xff_varias_lineas(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    h1 = [("X-Forwarded-For", "9.9.9.9"), ("X-Forwarded-For", "7.7.7.7")]
    h2 = [("X-Forwarded-For", "8.8.8.8"), ("X-Forwarded-For", "7.7.7.7")]
    assert subir(c, headers=h1).status_code == 200
    assert subir(c, headers=h2).status_code == 429


def test_ipv6_mismo_64_comparte_cuota(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c, headers={"X-Forwarded-For": "2001:db8:1:2::1"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "2001:db8:1:2:ffff::9"}).status_code == 429
    assert subir(c, headers={"X-Forwarded-For": "2001:db8:1:3::1"}).status_code == 200


def test_tope_de_ips(tmp_path, web, monkeypatch):
    import dflab.app.servidor as s
    monkeypatch.setattr(s, "MAX_IPS", 5)
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=100)
    c = TestClient(app)
    for i in range(12):
        subir(c, headers={"X-Forwarded-For": f"10.0.0.{i}"})
    assert len(app.state.visitas) == 5
    assert "10.0.0.11" in app.state.visitas and "10.0.0.0" not in app.state.visitas


def test_no_consume_cuota_en_413_y_415(tmp_path, web):
    an = Falso(fallo=ArchivoNoSoportado("no", barato=True))
    app, _, _ = hacer(tmp_path, web, an, por_hora=1)
    c = TestClient(app)
    assert subir(c, b"0" * (MAX_BYTES + 1024)).status_code == 413
    assert subir(c).status_code == 415
    assert subir(c).status_code == 415      # la cuota sigue intacta
    an.fallo = None
    assert subir(c).status_code == 200


def test_errores_en_espanol(tmp_path, web):
    app, _, _ = hacer(tmp_path, web)
    c = TestClient(app)
    for r in (c.get("/nada"), c.get("/api/analizar"), c.post("/api/analizar", data={"x": "1"}),
              c.post("/api/analizar", content=b"basura",
                     headers={"content-type": "multipart/form-data; boundary=B"})):
        assert list(r.json()) == ["error"], r.text
        assert "detail" not in r.text.lower() and "boundary" not in r.text.lower()
    assert c.post("/api/analizar", data={"x": "1"}).status_code == 400


def test_cuota_se_revalida_en_el_turno(tmp_path, web):
    libre = threading.Event()
    an = Falso(bloqueo=libre)
    app, _, _ = hacer(tmp_path, web, an, por_hora=2, cola_max=4)
    resultados = []
    with TestClient(app) as c:
        hilos = [threading.Thread(target=lambda: resultados.append(subir(c).status_code))
                 for _ in range(3)]
        for h in hilos:
            h.start()
        an.entro.acquire(timeout=10)
        for _ in range(100):
            if app.state.pendientes == 3:
                break
            threading.Event().wait(0.05)
        libre.set()
        for h in hilos:
            h.join(10)
    assert sorted(resultados) == [200, 200, 429]
    assert len(an.rutas) == 2


def test_tres_subidas_por_ip_como_maximo(tmp_path, web):
    libre = threading.Event()
    an = Falso(bloqueo=libre)
    app, _, _ = hacer(tmp_path, web, an, por_hora=100, cola_max=10)
    resultados = []
    with TestClient(app) as c:
        hilos = [threading.Thread(target=lambda: resultados.append(subir(c).status_code))
                 for _ in range(3)]
        for h in hilos:
            h.start()
        an.entro.acquire(timeout=10)
        for _ in range(100):
            if app.state.pendientes == 3:
                break
            threading.Event().wait(0.05)
        r = subir(c)
        libre.set()
        for h in hilos:
            h.join(10)
        assert r.status_code == 429
        assert "varios análisis en curso" in r.json()["error"]
        assert subir(c).status_code == 200      # el contador se libera al terminar


def test_plazo_de_subida(tmp_path, web):
    import asyncio

    from dflab.app.servidor import _Proteccion

    app, an, _ = hacer(tmp_path, web, plazo_cuerpo_s=0.3)
    mensajes = []

    async def correr():
        scope = {"type": "http", "method": "POST", "path": "/api/analizar", "headers": [
            (b"content-type", b"multipart/form-data; boundary=B"),
            (b"content-length", b"1000")], "client": ("1.2.3.4", 1), "query_string": b"",
            "http_version": "1.1", "scheme": "http", "server": ("t", 80), "root_path": ""}
        primera = True

        async def receive():
            nonlocal primera
            if primera:
                primera = False
                return {"type": "http.request", "body": b"--B\r\n", "more_body": True}
            await asyncio.sleep(5)      # el cliente deja de enviar
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(m):
            mensajes.append(m)

        await app(scope, receive, send)

    asyncio.run(correr())
    assert mensajes[0]["status"] == 408
    assert b"tard" in mensajes[1]["body"]
    assert an.rutas == []


def test_ipv4_mapeada_y_puertos(tmp_path, web, monkeypatch):
    monkeypatch.setenv("DFLAB_PROXIES_CONFIABLES", "1")
    app, _, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c, headers={"X-Forwarded-For": "1.2.3.4:5555"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "::ffff:1.2.3.4"}).status_code == 429
    assert subir(c, headers={"X-Forwarded-For": "[2001:db8::1]:443"}).status_code == 200
    assert subir(c, headers={"X-Forwarded-For": "2001:db8::2"}).status_code == 429


def test_415_caro_no_devuelve_cuota(tmp_path, web):
    an = Falso(fallo=ArchivoNoSoportado("tardó"))      # barato=False: tardó mucho en decodificar
    app, _, _ = hacer(tmp_path, web, an, por_hora=1)
    c = TestClient(app)
    assert subir(c).status_code == 415
    assert subir(c).status_code == 429


def test_415_barato_devuelve_cuota(tmp_path, web):
    an = Falso(fallo=ArchivoNoSoportado("no", barato=True))
    app, _, _ = hacer(tmp_path, web, an, por_hora=1)
    c = TestClient(app)
    assert subir(c).status_code == 415
    assert subir(c).status_code == 415


def test_connection_close_en_la_ruta_de_analisis(tmp_path, web):
    app, an, _ = hacer(tmp_path, web, por_hora=1)
    c = TestClient(app)
    assert subir(c).headers["connection"] == "close"                        # éxito
    assert subir(c).headers["connection"] == "close"                        # 429
    assert subir(c, b"0" * (MAX_BYTES + 1024)).headers["connection"] == "close"   # 413
    assert subir(c, b"0" * (21 * 1024 * 1024)).headers["connection"] == "close"   # 413 temprano
    assert c.post("/api/analizar", data={"x": "1"}).headers["connection"] == "close"  # 400
    assert "connection" not in c.get("/").headers


def _scope(longitud=None):
    h = [(b"content-type", b"multipart/form-data; boundary=B")]
    if longitud is not None:
        h.append((b"content-length", str(longitud).encode()))
    return {"type": "http", "method": "POST", "path": "/api/analizar", "headers": h,
            "client": ("1.2.3.4", 1), "query_string": b"", "http_version": "1.1",
            "scheme": "http", "server": ("t", 80), "root_path": ""}


def _correr(app, scope, pausa):
    import asyncio
    mensajes = []

    async def main():
        paso = 0

        async def receive():
            nonlocal paso
            paso += 1
            if paso == 1:
                return {"type": "http.request", "body": b"--B\r\n", "more_body": True}
            await asyncio.sleep(pausa)
            return {"type": "http.request", "body": b"--B--\r\n", "more_body": False}

        async def send(m):
            mensajes.append(m)

        await app(scope, receive, send)

    asyncio.run(main())
    return mensajes


def test_plazo_crece_con_el_tamano_declarado(tmp_path, web):
    app, _, _ = hacer(tmp_path, web, plazo_cuerpo_s=0.3)
    # 131072 B / 65536 B/s = 2 s: una pausa de 0.8 s no es un corte
    assert _correr(app, _scope(131072), 0.8)[0]["status"] != 408


def test_plazo_sin_longitud_declarada_no_crece(tmp_path, web):
    app, _, _ = hacer(tmp_path, web, plazo_cuerpo_s=0.3)
    msgs = _correr(app, _scope(None), 0.8)
    assert msgs[0]["status"] == 408
