# Despliegue de DeepHolmes en Hugging Face Spaces

Este documento recoge lo que la revisión de seguridad dejó pendiente de
verificar **antes** de hacer público el servicio, y los pasos para publicarlo.
Nada de esto se ha ejecutado: publicar es una acción pública que decide usted.

## Qué se empaqueta

- `Dockerfile` (Python 3.12, torch y torchvision CPU) y `README_SPACE.md`
  (cabecera de Spaces; se publica como `README.md`).
- `scripts/preparar_space.sh` arma un contexto limpio con `src/`, `web/app/`,
  `config/` y `pyproject.toml`. Nunca incluye `data/`, `external/`, `results/`
  ni archivos de trabajo locales.
- Detectores: imagen (CommFor-384 y CommFor Frontier) y voz (tropa-voice-mini).
- Los pesos no van en el repositorio del Space: el Dockerfile los descarga al
  construir desde los repositorios de sus autores, fijados a una revisión exacta
  (`src/dflab/modelos_origen.py`; verificados idénticos byte a byte a los
  evaluados). No hace falta token: los tres son públicos.
- Variable opcional `DFLAB_HILOS`: hilos de cálculo por detector. Por defecto
  son los procesadores disponibles para el proceso. En el Space gratuito
  conviene probar `DFLAB_HILOS=2` y medir el tiempo de un análisis en el paso
  de publicación.
- Variable opcional `DFLAB_MODELOS_DIR`: ubicación de los pesos (en la imagen
  es `/app/models`).

## Verificado con Cloudflare Tunnel (2026-11-26, deepholmes.alnas.dev)

- **Cabeceras lentas:** Cloudflare corta la conexión a los ~15 s.
- **Cuerpo lento:** Cloudflare retiene la subida en su borde y no abre conexión
  al servidor hasta tenerla completa (0 conexiones al origen con 5 subidas
  lentas abiertas). El origen no queda ocupado; las conexiones lentas las
  absorbe Cloudflare.
- **IP del cliente:** Cloudflare añade la IP real al final de
  `X-Forwarded-For` (una IP falsa del cliente queda a la izquierda), así que
  `DFLAB_PROXIES_CONFIABLES=1` es correcto y el cupo por IP no se evade.
- El contenedor solo escucha en `127.0.0.1`: la única entrada es el túnel.

Los puntos siguientes siguen valiendo si se cambia de proveedor (Hugging Face,
Oracle u otro): hay que repetir estas pruebas contra el nuevo.

## Requisitos a verificar antes de abrir al público

1. **Proxy con tiempos límite y límite de conexiones.** Uvicorn por sí solo no
   detiene un ataque de cabeceras lentas (slowloris) ni una inundación pura de
   conexiones. Hay que comprobar si el proxy de Hugging Face Spaces aplica
   tiempos límite de lectura de cabecera y de cuerpo, y límites de conexiones
   o de tasa por origen. La documentación de Spaces no lo garantiza, así que
   verifíquelo con una prueba controlada contra su propio Space (por ejemplo,
   abrir una conexión y enviar la cabecera byte a byte, y ver cuándo la corta
   el proxy). Si no lo hace, ponga delante nginx o Cloudflare (con el Space
   solo accesible a través de ellos) con `client_header_timeout`,
   `client_body_timeout`, `limit_conn` y `limit_req` o sus equivalentes.
2. **Dirección IP del cliente (`X-Forwarded-For`).** El cupo de 10 análisis por
   hora se cuenta por IP. Detrás de un proxy, sin configuración, todos los
   usuarios comparten la IP del proxy y el cupo se vuelve global (el décimo
   análisis de la hora bloquea a todos). Revise cómo el proxy de Hugging Face
   construye `X-Forwarded-For` (si añade la IP real al final de la lista o
   conserva valores enviados por el cliente) y fije
   `DFLAB_PROXIES_CONFIABLES` en consecuencia. Lo probable es `1` (un solo
   proxy de confianza). Compruébelo enviando una petición con un
   `X-Forwarded-For` falsificado y verificando que el cupo no se evade
   cambiándolo.
3. **Terceros.** La única petición a un tercero es la hoja de tipografías de
   Google Fonts desde la página (Inter y Newsreader). Está declarada en la
   página de privacidad. Si prefiere cero terceros, aloje las fuentes en
   `web/app/`.
4. **Riesgo residual.** Unas 16 direcciones IP bastan para ocupar las 48
   plazas de conexión durante unos 5 minutos (el plazo del cuerpo escala con
   un mínimo de 64 KB/s). Es una denegación de servicio parcial y temporal,
   sin fuga de datos. Se mitiga con el punto 1; sin él, se acepta
   conscientemente.
5. **Registros del proveedor.** Hugging Face puede llevar sus propios registros
   de acceso. La página de privacidad ya lo indica.

## Pasos para publicar (los ejecuta usted)

1. En huggingface.co cree un Space nuevo: SDK **Docker**, hardware **CPU
   basic**, visibilidad privada hasta terminar las pruebas.
2. En los ajustes del Space, sección "Variables and secrets":
   - Variable `DFLAB_PROXIES_CONFIABLES` = el valor que determinó en el punto 2.
3. Prepare el contexto: `scripts/preparar_space.sh /ruta/vacia`. Es un
   directorio nuevo; el script no publica nada.
4. Inicialice un repositorio git en ese directorio, añada el remoto del Space
   (`https://huggingface.co/spaces/USUARIO/NOMBRE`) y haga `git push`. Spaces
   construye la imagen y arranca el servicio en el puerto 7860.
5. Antes de difundir la dirección, repita las pruebas de los puntos 1 y 2
   contra el Space real y suba una imagen de `data/images` para comprobar el
   tiempo de respuesta.

## Prueba local (sin publicar)

```
scripts/preparar_space.sh --local /ruta/vacia
cd /ruta/vacia && docker build -t deepholmes . && docker run -p 7860:7860 deepholmes
```
