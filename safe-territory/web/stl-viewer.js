/* Shadovane STL viewport: real parametric shell geometry, lightweight WebGL.
   No image, no CDN. Parses binary or ASCII STL, orbit/zoom/pan, camera
   presets, wireframe, grid, axes, flow direction and an illustrative
   streamline overlay (clearly not CFD). */
(function (global) {
  'use strict';

  function base64ToBytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  /* Parse binary or ASCII STL into flat positions + per-face normals. */
  function parseSTL(input) {
    let bytes;
    if (typeof input === 'string') bytes = base64ToBytes(input);
    else if (input instanceof ArrayBuffer) bytes = new Uint8Array(input);
    else bytes = input;
    if (!bytes || bytes.length < 84) throw new Error('STL too short');
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const triCount = view.getUint32(80, true);
    const positions = [];
    const normals = [];
    if (84 + triCount * 50 === bytes.length && triCount > 0) {
      for (let i = 0; i < triCount; i++) {
        const o = 84 + i * 50;
        const nx = view.getFloat32(o, true), ny = view.getFloat32(o + 4, true), nz = view.getFloat32(o + 8, true);
        for (let v = 0; v < 3; v++) {
          positions.push(
            view.getFloat32(o + 12 + v * 12, true),
            view.getFloat32(o + 16 + v * 12, true),
            view.getFloat32(o + 20 + v * 12, true),
          );
          normals.push(nx, ny, nz);
        }
      }
    } else {
      const text = new TextDecoder().decode(bytes);
      const verts = [...text.matchAll(/vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g)];
      if (!verts.length || verts.length % 3) throw new Error('Unrecognised STL format');
      verts.forEach((m) => positions.push(+m[1], +m[2], +m[3]));
      for (let i = 0; i < positions.length; i += 9) {
        const ax = positions[i + 3] - positions[i], ay = positions[i + 4] - positions[i + 1], az = positions[i + 5] - positions[i + 2];
        const bx = positions[i + 6] - positions[i], by = positions[i + 7] - positions[i + 1], bz = positions[i + 8] - positions[i + 2];
        let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
        for (let v = 0; v < 3; v++) normals.push(nx, ny, nz);
      }
    }
    const pos = new Float32Array(positions);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < pos.length; i += 3) {
      for (let a = 0; a < 3; a++) {
        if (pos[i + a] < min[a]) min[a] = pos[i + a];
        if (pos[i + a] > max[a]) max[a] = pos[i + a];
      }
    }
    return {
      positions: pos,
      normals: new Float32Array(normals),
      triangleCount: pos.length / 9,
      bbox: { min, max },
      dimensions: { length: max[0] - min[0], width: max[1] - min[1], height: max[2] },
    };
  }

  /* Real side-profile silhouette from STL vertices, for candidate cards. */
  function drawSilhouette(canvas, mesh, selected) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0a0e14'; ctx.fillRect(0, 0, w, h);
    const bins = 96, top = new Array(bins).fill(-Infinity), bot = new Array(bins).fill(Infinity);
    const { min, max } = mesh.bbox, L = max[0] - min[0] || 1;
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const b = Math.min(bins - 1, Math.max(0, Math.floor((mesh.positions[i] - min[0]) / L * bins)));
      top[b] = Math.max(top[b], mesh.positions[i + 2]);
      bot[b] = Math.min(bot[b], mesh.positions[i + 2]);
    }
    const sx = (b) => 6 + b / (bins - 1) * (w - 12);
    const sy = (z) => h - 8 - (z / (max[2] * 1.12)) * (h - 18);
    ctx.beginPath();
    for (let b = 0; b < bins; b++) { const x = sx(b), y = sy(top[b]); b ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    for (let b = bins - 1; b >= 0; b--) ctx.lineTo(sx(b), sy(bot[b]));
    ctx.closePath();
    ctx.fillStyle = selected ? 'rgba(245,158,11,.28)' : 'rgba(143,168,191,.30)';
    ctx.fill();
    ctx.strokeStyle = selected ? '#f59e0b' : '#8fa8bf'; ctx.lineWidth = 1.4; ctx.stroke();
    ctx.strokeStyle = 'rgba(120,135,155,.5)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(4, sy(0)); ctx.lineTo(w - 4, sy(0)); ctx.stroke();
  }

  const VERT = `
    attribute vec3 aPos; attribute vec3 aNorm; attribute vec3 aColor;
    uniform mat4 uMVP; uniform mat4 uModel;
    varying vec3 vNorm; varying vec3 vWorld; varying vec3 vColor;
    void main(){
      vec4 world = uModel * vec4(aPos,1.0);
      vWorld = world.xyz;
      vNorm = normalize(mat3(uModel) * aNorm);
      vColor = aColor;
      gl_Position = uMVP * vec4(aPos,1.0);
    }`;
  const FRAG = `
    precision mediump float;
    varying vec3 vNorm; varying vec3 vWorld; varying vec3 vColor;
    uniform vec3 uEye; uniform float uFlat; uniform float uAlpha;
    void main(){
      if (uFlat > 0.5) { gl_FragColor = vec4(vColor, uAlpha); return; }
      vec3 N = normalize(vNorm);
      vec3 L1 = normalize(vec3(-0.45,-0.55,0.85));
      vec3 L2 = normalize(vec3(0.65,0.45,0.35));
      vec3 V = normalize(uEye - vWorld);
      float d1 = max(dot(N,L1),0.0);
      float d2 = max(dot(N,L2),0.0);
      vec3 H = normalize(L1+V);
      float spec = pow(max(dot(N,H),0.0),42.0) * 0.32;
      float fres = pow(1.0 - max(dot(N,V),0.0), 3.0) * 0.22;
      vec3 base = vec3(0.30,0.36,0.44);
      vec3 col = base * (0.30 + 0.78*d1 + 0.28*d2) + vec3(spec) + vec3(0.45,0.55,0.68)*fres;
      gl_FragColor = vec4(col,1.0);
    }`;

  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function mat4Multiply(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function lookAt(eye, center, up) {
    let fx = center[0] - eye[0], fy = center[1] - eye[1], fz = center[2] - eye[2];
    let l = Math.hypot(fx, fy, fz) || 1; fx /= l; fy /= l; fz /= l;
    let rx = fy * up[2] - fz * up[1], ry = fz * up[0] - fx * up[2], rz = fx * up[1] - fy * up[0];
    l = Math.hypot(rx, ry, rz) || 1; rx /= l; ry /= l; rz /= l;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    return new Float32Array([
      rx, ux, -fx, 0, ry, uy, -fy, 0, rz, uz, -fz, 0,
      -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      fx * eye[0] + fy * eye[1] + fz * eye[2], 1,
    ]);
  }

  const VIEWS = {
    Iso: { az: -142, el: 24, dist: 8.6 },
    Side: { az: -90, el: 5, dist: 8.2 },
    Top: { az: -90, el: 86, dist: 8.8 },
    Front: { az: 180, el: 9, dist: 7.6 },
  };

  function create(canvas, opts) {
    opts = opts || {};
    const gl = canvas.getContext('webgl', { antialias: true }) || canvas.getContext('experimental-webgl');
    if (!gl) { if (opts.onError) opts.onError('WebGL unavailable in this browser.'); return null; }

    function shader(type, src) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog); gl.useProgram(prog);
    const loc = {
      pos: gl.getAttribLocation(prog, 'aPos'),
      norm: gl.getAttribLocation(prog, 'aNorm'),
      color: gl.getAttribLocation(prog, 'aColor'),
      mvp: gl.getUniformLocation(prog, 'uMVP'),
      model: gl.getUniformLocation(prog, 'uModel'),
      eye: gl.getUniformLocation(prog, 'uEye'),
      flat: gl.getUniformLocation(prog, 'uFlat'),
      alpha: gl.getUniformLocation(prog, 'uAlpha'),
    };
    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    let mesh = null, meshMeta = null;
    let buffers = {};
    const cam = { az: VIEWS.Iso.az, el: VIEWS.Iso.el, dist: VIEWS.Iso.dist, target: [2.32, 0, 0.62] };
    const state = { view: 'Iso', wireframe: false, streamlines: false, grid: true, axes: true, triangles: 0 };
    let raf = 0;

    function makeBuffer(data) {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return b;
    }
    function lineBuffer(segments) {
      // segments: [x1,y1,z1, r,g,b, x2,y2,z2, r,g,b, ...]
      const pos = [], col = [], norm = [];
      for (let i = 0; i < segments.length; i += 12) {
        pos.push(segments[i], segments[i + 1], segments[i + 2], segments[i + 6], segments[i + 7], segments[i + 8]);
        col.push(segments[i + 3], segments[i + 4], segments[i + 5], segments[i + 9], segments[i + 10], segments[i + 11]);
        norm.push(0, 0, 1, 0, 0, 1);
      }
      return { pos: makeBuffer(new Float32Array(pos)), col: makeBuffer(new Float32Array(col)), norm: makeBuffer(new Float32Array(norm)), count: pos.length / 3 };
    }
    function buildSceneLines() {
      const L = mesh ? mesh.dimensions.length : 4.65;
      const seg = [];
      const push = (a, b, c) => seg.push(a[0], a[1], a[2], c[0], c[1], c[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      const grid = [0.16, 0.20, 0.26], gridMajor = [0.24, 0.30, 0.39];
      let gridSegCount = 0;
      for (let x = -1; x <= L + 1.01; x += 0.5) push([x, -2.2, 0], [x, 2.2, 0], Math.abs(x % 1) < 0.01 ? gridMajor : grid);
      for (let y = -2; y <= 2.01; y += 0.5) push([-1, y, 0], [L + 1, y, 0], Math.abs(y % 1) < 0.01 ? gridMajor : grid);
      gridSegCount = seg.length;
      // Axes at nose ground corner: X red (length), Y green (width), Z blue (height)
      push([-0.55, -1.55, 0.02], [0.45, -1.55, 0.02], [0.88, 0.42, 0.36]);
      push([-0.55, -1.55, 0.02], [-0.55, -0.75, 0.02], [0.55, 0.78, 0.45]);
      push([-0.55, -1.55, 0.02], [-0.55, -1.55, 0.85], [0.45, 0.65, 0.92]);
      // Flow direction: front (nose, x=0) to rear, amber, near side
      const amber = [0.96, 0.62, 0.10];
      push([-1.15, -1.55, 0.95], [L + 0.85, -1.55, 0.95], amber);
      push([L + 0.85, -1.55, 0.95], [L + 0.55, -1.68, 0.95], amber);
      push([L + 0.85, -1.55, 0.95], [L + 0.55, -1.42, 0.95], amber);
      buffers.scene = lineBuffer(seg);
      buffers.grid = lineBuffer(seg.slice(0, gridSegCount));
      buffers.axesFlow = lineBuffer(seg.slice(gridSegCount));

      // Illustrative streamlines only: smooth analytic curves over the shell.
      const sSeg = [];
      const sCol = [0.55, 0.70, 0.86];
      const heights = [0.45, 0.75, 1.05, 1.35, 1.62];
      const offsets = [-1.35, -0.95, -0.55, -0.2, 0.2, 0.55, 0.95, 1.35];
      offsets.forEach((y0) => {
        heights.forEach((z0) => {
          let prev = null;
          for (let i = 0; i <= 56; i++) {
            const x = -1.25 + (L + 2.5) * i / 56;
            const bump = Math.exp(-Math.pow((x - L * 0.52) / (L * 0.34), 2));
            const near = Math.max(0, 1 - Math.abs(y0) / 1.5) * Math.max(0, 1 - Math.abs(z0 - 0.95) / 1.1);
            const z = z0 + 0.42 * bump * near + (z0 < 0.6 ? 0.10 * bump : 0);
            const y = y0 * (1 + 0.20 * bump * Math.max(0, 1 - Math.abs(z0 - 0.8)));
            const p = [x, y, Math.max(0.06, z)];
            if (prev) sSeg.push(prev[0], prev[1], prev[2], sCol[0], sCol[1], sCol[2], p[0], p[1], p[2], sCol[0], sCol[1], sCol[2]);
            prev = p;
          }
        });
      });
      buffers.stream = lineBuffer(sSeg);
    }
    buildSceneLines();

    function loadSTL(input, meta) {
      mesh = parseSTL(input);
      meshMeta = meta || {};
      state.triangles = mesh.triangleCount;
      const colors = new Float32Array(mesh.positions.length);
      const smooth = new Float32Array(mesh.normals);
      {
        const acc = new Map();
        const key = (i) => mesh.positions[i].toFixed(5) + ',' + mesh.positions[i + 1].toFixed(5) + ',' + mesh.positions[i + 2].toFixed(5);
        for (let i = 0; i < mesh.positions.length; i += 3) {
          const k = key(i);
          const a = acc.get(k) || [0, 0, 0];
          a[0] += mesh.normals[i]; a[1] += mesh.normals[i + 1]; a[2] += mesh.normals[i + 2];
          acc.set(k, a);
        }
        for (let i = 0; i < mesh.positions.length; i += 3) {
          const a = acc.get(key(i));
          const l = Math.hypot(a[0], a[1], a[2]) || 1;
          smooth[i] = a[0] / l; smooth[i + 1] = a[1] / l; smooth[i + 2] = a[2] / l;
        }
      }
      buffers.solid = {
        pos: makeBuffer(mesh.positions),
        norm: makeBuffer(smooth),
        col: makeBuffer(colors),
        count: mesh.positions.length / 3,
      };
      const edgeSeg = [];
      const ec = [0.62, 0.72, 0.84];
      const p = mesh.positions;
      for (let i = 0; i < p.length; i += 9) {
        for (let e = 0; e < 3; e++) {
          const a = i + e * 3, b = i + ((e + 1) % 3) * 3;
          edgeSeg.push(p[a], p[a + 1], p[a + 2], ec[0], ec[1], ec[2], p[b], p[b + 1], p[b + 2], ec[0], ec[1], ec[2]);
        }
      }
      buffers.edges = lineBuffer(edgeSeg);
      cam.target = [(mesh.bbox.min[0] + mesh.bbox.max[0]) / 2, 0, mesh.dimensions.height * 0.44];
      buildSceneLines();
      requestRender();
      if (opts.onLoad) opts.onLoad(mesh, meshMeta);
      return mesh;
    }

    function eyePos() {
      const az = cam.az * Math.PI / 180, el = cam.el * Math.PI / 180;
      const aspect = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
      const dist = cam.dist / Math.min(1.45, Math.max(1, 1.5 / Math.max(aspect, 0.6)));
      return [
        cam.target[0] + dist * Math.cos(el) * Math.cos(az),
        cam.target[1] + dist * Math.cos(el) * Math.sin(az),
        cam.target[2] + dist * Math.sin(el),
      ];
    }
    function bind(buf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.pos); gl.enableVertexAttribArray(loc.pos); gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.norm); gl.enableVertexAttribArray(loc.norm); gl.vertexAttribPointer(loc.norm, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.col); gl.enableVertexAttribArray(loc.color); gl.vertexAttribPointer(loc.color, 3, gl.FLOAT, false, 0, 0);
    }
    function render() {
      raf = 0;
      const dpr = Math.min(global.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.027, 0.035, 0.047, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      const eye = eyePos();
      const up = Math.abs(cam.el) > 80 ? [0, 1, 0] : [0, 0, 1];
      const mvp = mat4Multiply(mat4Perspective(0.72, w / h, 0.1, 60), lookAt(eye, cam.target, up));
      gl.uniformMatrix4fv(loc.mvp, false, mvp);
      gl.uniformMatrix4fv(loc.model, false, identity);
      gl.uniform3fv(loc.eye, eye);

      gl.uniform1f(loc.flat, 1);
      gl.uniform1f(loc.alpha, 1);
      if (state.grid && buffers.grid) { bind(buffers.grid); gl.drawArrays(gl.LINES, 0, buffers.grid.count); }
      if (state.axes && buffers.axesFlow) { bind(buffers.axesFlow); gl.drawArrays(gl.LINES, 0, buffers.axesFlow.count); }
      if (mesh && buffers.solid) {
        if (!state.wireframe) {
          gl.uniform1f(loc.flat, 0);
          bind(buffers.solid);
          gl.drawArrays(gl.TRIANGLES, 0, buffers.solid.count);
          // Faint mesh overlay so the shell reads as geometry, not a render.
          gl.uniform1f(loc.flat, 1);
          gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.uniform1f(loc.alpha, 0.16);
          bind(buffers.edges); gl.drawArrays(gl.LINES, 0, buffers.edges.count);
          gl.uniform1f(loc.alpha, 1);
          gl.disable(gl.BLEND);
        } else {
          gl.uniform1f(loc.flat, 1);
          bind(buffers.edges);
          gl.drawArrays(gl.LINES, 0, buffers.edges.count);
        }
      }
      if (state.streamlines && buffers.stream) {
        gl.uniform1f(loc.flat, 1);
        gl.uniform1f(loc.alpha, 0.8);
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        bind(buffers.stream);
        gl.drawArrays(gl.LINES, 0, buffers.stream.count);
        gl.uniform1f(loc.alpha, 1);
        gl.disable(gl.BLEND);
      }
    }
    function requestRender() { if (!raf) raf = requestAnimationFrame(render); }

    function setView(name) {
      const v = VIEWS[name]; if (!v) return;
      state.view = name;
      cam.az = v.az; cam.el = v.el; cam.dist = v.dist;
      cam.target = mesh ? [(mesh.bbox.min[0] + mesh.bbox.max[0]) / 2, 0, mesh.dimensions.height * 0.44] : [2.32, 0, 0.62];
      requestRender();
      if (opts.onView) opts.onView(name);
    }

    const pointers = new Map();
    let pinchDist = 0;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
      if (pointers.size === 2) {
        const pts = [...pointers.values()];
        pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
    });
    canvas.addEventListener('pointermove', (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: prev.button });
      if (pointers.size === 2) {
        const pts = [...pointers.values()];
        const d = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (pinchDist > 0) cam.dist = Math.min(16, Math.max(3.2, cam.dist * pinchDist / Math.max(d, 1)));
        pinchDist = d;
      } else if (e.shiftKey || prev.button === 2 || prev.button === 1) {
        const scale = cam.dist * 0.0016;
        const az = cam.az * Math.PI / 180;
        cam.target[0] += (Math.sin(az) * dx) * scale;
        cam.target[1] += (-Math.cos(az) * dx) * scale;
        cam.target[2] = Math.min(2.4, Math.max(0, cam.target[2] + dy * scale));
      } else {
        cam.az -= dx * 0.45;
        cam.el = Math.min(88, Math.max(-12, cam.el + dy * 0.35));
        state.view = 'Custom';
        if (opts.onView) opts.onView('Custom');
      }
      requestRender();
    });
    const endPointer = (e) => { pointers.delete(e.pointerId); pinchDist = 0; };
    canvas.addEventListener('pointerup', endPointer);
    canvas.addEventListener('pointercancel', endPointer);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      cam.dist = Math.min(16, Math.max(3.2, cam.dist * (e.deltaY > 0 ? 1.09 : 0.92)));
      requestRender();
    }, { passive: false });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('dblclick', () => setView('Iso'));
    canvas.addEventListener('keydown', (e) => {
      const step = 6;
      if (e.key === 'ArrowLeft') cam.az -= step;
      else if (e.key === 'ArrowRight') cam.az += step;
      else if (e.key === 'ArrowUp') cam.el = Math.min(88, cam.el + step);
      else if (e.key === 'ArrowDown') cam.el = Math.max(-12, cam.el - step);
      else if (e.key === '+' || e.key === '=') cam.dist = Math.max(3.2, cam.dist * 0.9);
      else if (e.key === '-') cam.dist = Math.min(16, cam.dist * 1.1);
      else return;
      e.preventDefault(); state.view = 'Custom'; requestRender();
    });
    if (global.ResizeObserver) new ResizeObserver(requestRender).observe(canvas);
    global.addEventListener('resize', requestRender);
    requestRender();

    return {
      loadSTL,
      setView,
      setWireframe(on) { state.wireframe = !!on; requestRender(); return state.wireframe; },
      setStreamlines(on) { state.streamlines = !!on; requestRender(); return state.streamlines; },
      setGrid(on) { state.grid = !!on; requestRender(); return state.grid; },
      setAxes(on) { state.axes = !!on; requestRender(); return state.axes; },
      getState() { return { ...state, az: cam.az, el: cam.el, dist: cam.dist, meta: meshMeta }; },
      getMesh() { return mesh; },
      render: requestRender,
    };
  }

  const api = { parseSTL, drawSilhouette, create, VIEWS, base64ToBytes };
  global.ShadovaneSTLViewer = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
