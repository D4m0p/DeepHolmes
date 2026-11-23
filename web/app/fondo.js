// Fondo pintado de la portada: noche lavanda con una onda de voz. Solo decoración.
(function () {
  var c = document.getElementById("fondo");
  if (!c || !c.getContext) return;
  var x = c.getContext("2d");
  function dibujar() {
    var r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    if (!r.width || !r.height) return;
    c.width = r.width * d; c.height = r.height * d;
    x.setTransform(d, 0, 0, d, 0, 0);
    var w = r.width, h = r.height;
    var g = x.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, "#8a83c2"); g.addColorStop(.45, "#46557d"); g.addColorStop(1, "#1d1a2a");
    x.fillStyle = g; x.fillRect(0, 0, w, h);
    var s = 11, i, k;
    function rnd() { s = (s * 16807) % 2147483647; return s / 2147483647; }
    for (i = 0; i < 260; i++) {
      x.globalAlpha = .05 + rnd() * .08; x.fillStyle = rnd() < .5 ? "#cbbde3" : "#efe8f3";
      x.beginPath(); x.ellipse(rnd() * w, rnd() * h * .6, 6 + rnd() * 40, 2 + rnd() * 8, rnd() * 3, 0, 7); x.fill();
    }
    x.globalAlpha = 1;
    var col = ["#efe8f3", "#cbbde3", "#ab9ccc", "#eaa0b6", "#8a83c2"];
    for (k = 0; k < 5; k++) {
      x.strokeStyle = col[k]; x.globalAlpha = .35 - k * .05; x.lineWidth = 2.2 - k * .3; x.beginPath();
      for (var px = 0; px <= w; px += 3) {
        var t = px / w, env = Math.pow(Math.sin(Math.PI * t), 1.3);
        var y = h * .93 + Math.sin(t * 38 + k) * env * (22 + k * 5) * Math.sin(t * 7.3 + k * .7);
        if (px) x.lineTo(px, y); else x.moveTo(px, y);
      }
      x.stroke();
    }
    x.globalAlpha = .06;
    for (i = 0; i < 9000; i++) { x.fillStyle = rnd() < .5 ? "#000" : "#fff"; x.fillRect(rnd() * w, rnd() * h, 1, 1); }
    x.globalAlpha = 1;
  }
  dibujar();
  if (window.ResizeObserver) new ResizeObserver(dibujar).observe(c.parentNode);
  else window.addEventListener("resize", dibujar);
})();
