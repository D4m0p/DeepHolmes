// Herramienta de análisis. Todo texto que viene del servidor se pinta con textContent:
// los metadatos de un archivo (EXIF) los controla quien lo envía.
(function () {
  "use strict";
  var MAX = 20 * 1024 * 1024;
  var ERR_GRANDE = "El archivo supera el máximo de 20 MB. Elija uno más pequeño.";
  var ERR_RED = "No pudimos conectar con el servidor. Revise su conexión e intente de nuevo.";
  var ERR_COLA = "Hay muchas personas usando el detector; intente en un minuto.";
  var ERR_GENERICO = "Ocurrió un problema al analizar el archivo. Intente de nuevo más tarde.";
  var ICONO = { real: "✓", duda: "?", generado: "!" };
  var MARCA = { ok: "✓", aviso: "!", info: "i" };

  var entrada = document.getElementById("archivo");
  var zona = document.getElementById("zona");
  var res = document.getElementById("res");
  var chip = document.getElementById("chip");
  var nombre = document.getElementById("nombre");
  var estadoChip = document.getElementById("estado-chip");
  if (!entrada || !zona || !res) return;

  var ejemplo = Array.prototype.slice.call(res.childNodes);
  // Se activa después de pintar el ejemplo para que no se anuncie.
  res.setAttribute("aria-live", "polite");
  res.setAttribute("aria-atomic", "true");
  var ocupado = false;

  function el(tag, clase, texto) {
    var e = document.createElement(tag);
    if (clase) e.className = clase;
    if (texto !== undefined) e.textContent = texto;
    return e;
  }
  function vaciar() { while (res.firstChild) res.removeChild(res.firstChild); }
  function tamano(n) { return n < 1048576 ? Math.max(1, Math.round(n / 1024)) + " KB" : (n / 1048576).toFixed(1).replace(".", ",") + " MB"; }

  function mostrarEstado(texto) {
    vaciar();
    res.setAttribute("data-v", "duda");
    res.appendChild(el("div", "estado", texto));
    estadoChip.textContent = texto;
  }

  function otro() {
    var b = el("button", "pill suave chica", "Analizar otro archivo");
    b.type = "button";
    b.addEventListener("click", function () { volver(true); });
    return b;
  }

  function mostrarError(texto) {
    vaciar();
    res.setAttribute("data-v", "duda");
    var e = el("div", "error");
    e.appendChild(el("b", "", "No pudimos analizarlo. "));
    e.appendChild(document.createTextNode(texto));
    res.appendChild(e);
    res.appendChild(otro());
    estadoChip.textContent = "con error";
    e.tabIndex = -1;
    e.focus();
  }

  function mostrarResultado(d) {
    var v = ICONO[d.veredicto] ? d.veredicto : "duda";
    vaciar();
    res.setAttribute("data-v", v);
    if (d.experimental) res.appendChild(el("span", "chip", "Voz · experimental"));
    var ver = el("div", "ver");
    var ic = el("span", "ic", ICONO[v]);
    ic.setAttribute("aria-hidden", "true");
    ver.appendChild(ic);
    var tit = el("b", "", String(d.titulo || ""));
    tit.tabIndex = -1;
    ver.appendChild(tit);
    res.appendChild(ver);
    if (Array.isArray(d.razones) && d.razones.length) {
      var ul = el("ul", "why");
      d.razones.forEach(function (r) {
        var li = el("li", "", String(r.texto || ""));
        li.setAttribute("data-i", MARCA[r.tipo] || "i");
        ul.appendChild(li);
      });
      res.appendChild(ul);
    }
    if (d.consejo) {
      var n = el("div", "next");
      n.appendChild(el("b", "", "¿Qué puede hacer? "));
      n.appendChild(document.createTextNode(String(d.consejo)));
      res.appendChild(n);
    }
    if (typeof d.segundos === "number")
      res.appendChild(el("p", "meta", "Análisis en " + d.segundos.toFixed(1).replace(".", ",") + " s"));
    res.appendChild(otro());
    estadoChip.textContent = "listo";
    tit.focus();
  }

  function volver(abrir) {
    ocupado = false;
    zona.classList.remove("ocupada");
    entrada.disabled = false;
    entrada.value = "";
    chip.hidden = true;
    res.setAttribute("aria-live", "off");
    vaciar();
    res.setAttribute("data-v", "duda");
    ejemplo.forEach(function (n) { res.appendChild(n); });
    setTimeout(function () { res.setAttribute("aria-live", "polite"); }, 300);
    entrada.focus();
    if (abrir) entrada.click();
  }

  function terminar() {
    ocupado = false;
    zona.classList.remove("ocupada");
    entrada.disabled = false;
    entrada.value = "";
  }

  function analizar(archivo) {
    if (ocupado || !archivo) return;
    nombre.textContent = archivo.name;
    chip.hidden = false;
    if (archivo.size > MAX) { entrada.value = ""; mostrarError(ERR_GRANDE); return; }
    ocupado = true;
    zona.classList.add("ocupada");
    entrada.disabled = true;
    mostrarEstado("Subiendo…");

    var datos = new FormData();
    datos.append("archivo", archivo);
    var xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analizar");
    xhr.timeout = 660000;
    xhr.upload.onload = function () { mostrarEstado("Analizando…"); };
    xhr.onload = function () {
      terminar();
      var d = null;
      try { d = JSON.parse(xhr.responseText); } catch (e) { d = null; }
      if (xhr.status >= 200 && xhr.status < 300 && d && d.veredicto) mostrarResultado(d);
      else if (d && typeof d.error === "string") mostrarError(d.error);
      else mostrarError(xhr.status === 503 ? ERR_COLA : ERR_GENERICO);
    };
    xhr.onerror = xhr.ontimeout = function () { terminar(); mostrarError(ERR_RED); };
    xhr.send(datos);
  }

  entrada.addEventListener("change", function () { analizar(entrada.files && entrada.files[0]); });
  ["dragenter", "dragover"].forEach(function (t) {
    zona.addEventListener(t, function (e) { e.preventDefault(); zona.classList.add("sobre"); });
  });
  ["dragleave", "drop"].forEach(function (t) {
    zona.addEventListener(t, function (e) { e.preventDefault(); zona.classList.remove("sobre"); });
  });
  zona.addEventListener("drop", function (e) {
    var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) analizar(f);
  });

  // Soltar un archivo fuera de la zona no debe abrirlo en el navegador.
  ["dragover", "drop"].forEach(function (t) {
    document.addEventListener(t, function (e) { e.preventDefault(); });
  });

  // Los botones «Analizar un archivo» llevan a la herramienta y dejan el foco en ella.
  function irAHerramienta() { entrada.focus({ preventScroll: true }); }
  Array.prototype.forEach.call(document.querySelectorAll("[data-analizar]"), function (a) {
    a.addEventListener("click", function () { setTimeout(irAHerramienta, 0); });
  });
  if (location.hash === "#herramienta") irAHerramienta();
})();
