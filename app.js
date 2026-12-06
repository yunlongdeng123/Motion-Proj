'use strict';
(() => {
  const data = window.SHOWCASE;
  if (!data) return;
  const $ = (id) => document.getElementById(id);
  const on = (id, event, callback) => $(id).addEventListener(event, callback);
  const setPressed = (selector, active) => document.querySelectorAll(selector).forEach((button) => {
    button.setAttribute('aria-pressed', String(button === active));
  });

  for (const [input, panel] of [['hero-split', '.hero-swipe'], ['baseline-split', '#baseline-comparison'], ['edit-split', '#edit-comparison']]) {
    on(input, 'input', () => document.querySelector(panel).style.setProperty('--split', `${$(input).value}%`));
  }

  // 同一物理相机状态的两张原生输出，不进行重投影或画面配准。
  const cameraNames = { CAM_FRONT: '前视', CAM_FRONT_LEFT: '左前视', CAM_FRONT_RIGHT: '右前视' };
  function updateComparison() {
    const example = data.comparison[Number($('comparison-example').value)];
    $('baseline-image').src = example.baseline;
    $('ours-image').src = example.ours;
    $('version-label').textContent = example.version;
    $('ours-image').alt = `Motion-Proj ${example.version} / ${example.raw} / ${cameraNames[example.camera]} / 原机位三维渲染`;
    $('baseline-image').alt = `HUGSIM / ${example.raw} / ${cameraNames[example.camera]} / 同物理相机状态三维渲染`;
    $('comparison-caption').textContent = `scene-065 / ${example.raw} / ${cameraNames[example.camera]} / 原机位`;
  }
  on('comparison-example', 'change', updateComparison);
  document.querySelectorAll('[data-layout]').forEach((button) => button.addEventListener('click', () => {
    const parallel = button.dataset.layout === 'parallel';
    $('baseline-comparison').classList.toggle('parallel', parallel);
    $('baseline-range-row').hidden = parallel;
    setPressed('[data-layout]', button);
  }));

  let editMode = 'delete';
  function updateEdit() {
    const frame = data.edits[Number($('edit-frame').value)];
    const deleting = editMode === 'delete';
    $('edit-before').src = deleting ? frame.joint : frame.native;
    $('edit-after').src = deleting ? frame.delete_a9 : frame.joint;
    $('edit-title').textContent = deleting ? '移除前车，恢复被遮挡内容' : '修复道路与背景，保留车辆身份';
    $('edit-description').textContent = deleting ? '删除目标白色车辆 A9，恢复原遮挡区域，保留相邻车辆和街景。' : '以原 S1 渲染为输入，使用固定外观参考修复背景与道路，并分层保留车辆。';
    $('edit-after-label').textContent = deleting ? '删除目标' : '固定参考修复';
    $('edit-before-label').textContent = deleting ? '保留目标' : 'S1 渲染输入';
    $('edit-before').alt = `${frame.label} / ${deleting ? '保留 A9 的固定参考输出' : '原 S1 原生渲染输入'}`;
    $('edit-after').alt = `${frame.label} / ${deleting ? '删除 A9 并恢复遮挡内容' : '固定参考外观修复'} / 图像域编辑`;
    $('edit-caption').textContent = `scene-065 / ${frame.label} / 固定参考编辑${frame.raw === 119 ? ' · 既有参考帧' : '输出'}`;
  }
  document.querySelectorAll('[data-edit]').forEach((button) => button.addEventListener('click', () => {
    editMode = button.dataset.edit;
    setPressed('[data-edit]', button);
    updateEdit();
  }));
  on('edit-frame', 'change', updateEdit);

  const canvas = $('trajectory');
  const ctx = canvas.getContext('2d');
  const branches = data.loop.branches;
  let frameIndex = 0;
  let playing = false;
  let animation = null;
  let lastTime = null;
  let observationIndex = -1;
  const selectedBranch = () => branches[$('loop-case').value];
  const nearestDecision = (branch, t) => branch.decisions.reduce((chosen, frame) => frame.t <= t + .001 ? frame : chosen, branch.decisions[0]);
  const chart = { left: 86, right: 920, top: 48, bottom: 518, xMin: -1, xMax: 36, yMin: -2.2, yMax: .8 };
  const px = (x) => chart.left + (x - chart.xMin) / (chart.xMax - chart.xMin) * (chart.right - chart.left);
  const py = (y) => chart.bottom - (y - chart.yMin) / (chart.yMax - chart.yMin) * (chart.bottom - chart.top);
  function line(points, color, width, dash = []) {
    if (!points.length) return;
    ctx.beginPath();
    points.forEach((p, index) => { if (index === 0) ctx.moveTo(px(p[0]), py(p[1])); else ctx.lineTo(px(p[0]), py(p[1])); });
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function drawChart() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#111922';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = '20px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#a1b0bf';
    ctx.textAlign = 'center';
    for (let x = 0; x <= 35; x += 5) {
      line([[x, chart.yMin], [x, chart.yMax]], '#263340', 1);
      ctx.fillText(String(x), px(x), chart.bottom + 34);
    }
    ctx.textAlign = 'right';
    for (let y = -2; y <= .5; y += .5) {
      line([[chart.xMin, y], [chart.xMax, y]], y === 0 ? '#415265' : '#263340', y === 0 ? 1.8 : 1);
      ctx.fillStyle = '#a1b0bf';
      ctx.fillText(y.toFixed(1), chart.left - 13, py(y) + 7);
    }
    ctx.textAlign = 'center';
    ctx.fillText('前进距离 / m', (chart.left + chart.right) / 2, 589);
    ctx.save();ctx.translate(24, (chart.top + chart.bottom) / 2);ctx.rotate(-Math.PI / 2);ctx.fillText('横向位置 / m', 0, 0);ctx.restore();
    ctx.textAlign = 'left';ctx.font = '18px "Segoe UI", "Microsoft YaHei", sans-serif';ctx.fillStyle = '#7e91a4';ctx.fillText('局部坐标 · 两轴独立比例', chart.left, 25);

    const native = branches.native;
    const edited = selectedBranch();
    ctx.save();ctx.beginPath();ctx.rect(chart.left, chart.top, chart.right-chart.left, chart.bottom-chart.top);ctx.clip();
    for (const [branch, color, faint] of [[native, '#77c8e2', '#77c8e23a'], [edited, '#b6f09c', '#b6f09c3a']]) {
      line(branch.frames.map((f) => f.ego), faint, 3);
      line(branch.frames.slice(0, frameIndex + 1).map((f) => f.ego), color, 4);
      const frame = branch.frames[frameIndex];
      const decision = nearestDecision(branch, frame.t);
      const pose = branch.frames[Math.round(decision.t / .05)].ego;
      // 归档已将规划转换到场景局部世界坐标，直接按原坐标绘制。
      line([pose, ...decision.plan], color, 2, [8, 7]);
      ctx.beginPath();ctx.arc(px(frame.ego[0]), py(frame.ego[1]), 7, 0, Math.PI * 2);ctx.fillStyle = color;ctx.fill();ctx.strokeStyle = '#111922';ctx.lineWidth = 2;ctx.stroke();
    }
    ctx.restore();
  }
  function updateLoop() {
    frameIndex = Number($('loop-time').value);
    const frame = branches.native.frames[frameIndex];
    $('loop-time-label').value = `${frame.t.toFixed(2)} s`;
    const observations = branches.native.observations;
    let nextIndex = 0;
    observations.forEach((observation, index) => { if (observation.t <= frame.t + .001) nextIndex = index; });
    if (observationIndex !== nextIndex) {
      observationIndex = nextIndex;
      $('loop-image').src = observations[nextIndex].image;
      $('loop-image').alt = `LTF 原始分支 / ${observations[nextIndex].t.toFixed(1)} s / 真实三维渲染观测`;
    }
    $('observation-time').textContent = `${observations[nextIndex].t.toFixed(1)} s`;
    $('trajectory-difference').innerHTML = `${selectedBranch().common_decision_max_difference_m.toFixed(3)} <small>m</small>`;
    drawChart();
  }
  function stopPlayback() {
    playing = false;
    if (animation !== null) cancelAnimationFrame(animation);
    animation = null;lastTime = null;
    $('play-loop').textContent = '播放';
    $('play-loop').setAttribute('aria-label', '播放闭环轨迹回放');
  }
  function tick(timestamp) {
    if (!playing) return;
    if (lastTime === null) lastTime = timestamp;
    const advance = Math.floor((timestamp - lastTime) / 50);
    if (advance > 0) {
      const next = Math.min(120, frameIndex + advance);
      lastTime += advance * 50;
      $('loop-time').value = String(next);
      updateLoop();
      if (next === 120) { stopPlayback(); return; }
    }
    animation = requestAnimationFrame(tick);
  }
  on('play-loop', 'click', () => {
    if (playing) { stopPlayback(); return; }
    if (frameIndex === 120) { $('loop-time').value = '0'; updateLoop(); }
    playing = true;lastTime = null;
    $('play-loop').textContent = '暂停';
    $('play-loop').setAttribute('aria-label', '暂停闭环轨迹回放');
    animation = requestAnimationFrame(tick);
  });
  on('loop-time', 'input', () => { stopPlayback(); updateLoop(); });
  on('loop-case', 'change', () => { stopPlayback(); updateLoop(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stopPlayback(); });
  if ('IntersectionObserver' in window) {
    const playbackObserver = new IntersectionObserver((entries) => {
      if (!entries[0].isIntersecting) stopPlayback();
    }, { threshold: .05 });
    playbackObserver.observe($('closed-loop'));
    const navObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        document.querySelectorAll('.site-header nav a').forEach((link) => {
          if (link.hash === `#${entry.target.id}`) link.setAttribute('aria-current', 'location');
          else link.removeAttribute('aria-current');
        });
      });
    }, { rootMargin: '-20% 0px -55% 0px' });
    ['research', 'comparison', 'editing', 'closed-loop'].forEach((id) => navObserver.observe($(id)));
  }
  updateComparison();updateEdit();updateLoop();
})();
