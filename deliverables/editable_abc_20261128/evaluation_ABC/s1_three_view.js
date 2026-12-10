(() => {
  'use strict';
  const data = window.S1ThreeView;
  const el = name => document.getElementById('tri-' + name);
  const method = el('method'), subset = el('set'), seek = el('seek');
  const ctx = Array.from(el('views').querySelectorAll('canvas'), c => c.getContext('2d'));
  if (!data || !data.series.length) { el('status').textContent = '三摄媒体索引未载入'; return; }
  let series, times = [], position = 0, drawId = 0, playing = false, timer = 0;
  const cache = new Map();
  const pad = n => String(n).padStart(3,'0');
  function fetchFrame(i) {
    const url = series.folder + '/raw' + pad(times[i]) + '.png';
    if (!cache.has(url)) {
      const image = new Image();
      image.src = url;
      cache.set(url, image.decode().then(() => image).catch(err => {cache.delete(url); throw err;}));
      if (cache.size > 18) cache.delete(cache.keys().next().value);
    }
    return cache.get(url);
  }
  function stop() {
    playing = false;
    clearTimeout(timer);
    el('play').textContent = '播放';
    el('play').setAttribute('aria-pressed','false');
  }
  async function draw(index) {
    const id = ++drawId;
    position = Math.max(0, Math.min(times.length-1, index));
    seek.value = String(position);
    el('prev').disabled = position === 0;
    el('next').disabled = position === times.length-1;
    try {
      const image = await fetchFrame(position);
      if (id !== drawId) return false;
      if (image.width !== 1440 || image.height !== 320) throw Error('三视图幅异常');
      ctx.forEach((c,i) => c.drawImage(image, i*480,0,480,320,0,0,480,320));
      const raw = times[position];
      el('views').dataset.raw = String(raw);
      el('views').dataset.source = series.key;
      el('clock').textContent = 'raw' + pad(raw) + '　·　' + (raw/10).toFixed(1) + ' 秒　·　' +
        (raw % 5 === 4 ? '留出时刻' : '拟合时刻');
      el('status').textContent = times.length + ' 个同步时刻';
      if (position < times.length-1) fetchFrame(position+1).catch(() => {});
      return true;
    } catch (err) {
      if (id === drawId) {
        stop();
        ctx.forEach(c => c.clearRect(0,0,480,320));
        delete el('views').dataset.raw;
        el('clock').textContent = 'raw' + pad(times[position]);
        el('status').textContent = '该帧读取失败，请检查本地媒体目录';
      }
      return false;
    }
  }
  function select() {
    const old = times[position] ?? 39;
    stop();
    series = data.series.find(s => s.key === method.value);
    times = series.raw.filter(r => subset.value === 'all' || r % 5 === 4);
    seek.max = String(times.length-1);
    const nearest = times.reduce((best,r,i) => Math.abs(r-old)<Math.abs(times[best]-old) ? i : best,0);
    const movie = el('mp4');
    movie.hidden = !series.video;
    if (series.video) movie.href = movie.dataset.file = series.video;
    else movie.removeAttribute('href');
    draw(nearest);
  }
  function single(delta) {stop(); draw(position+delta);}
  async function tick() {
    if (!playing || position >= times.length-1) {stop();return;}
    const delay = (times[position+1]-times[position])*100;
    timer = setTimeout(async () => { if (playing && await draw(position+1) && playing) tick(); },delay);
  }
  el('prev').onclick = () => single(-1);
  el('next').onclick = () => single(1);
  el('play').onclick = async () => {
    if (playing) {stop();return;}
    if (position===times.length-1 && !await draw(0)) return;
    playing=true;el('play').textContent='暂停';el('play').setAttribute('aria-pressed','true');tick();
  };
  seek.oninput = () => {stop();draw(Number(seek.value));};
  method.onchange = subset.onchange = select;
  for (const row of data.series) method.add(new Option(row.label,row.key));
  method.value=data.preferred;
  if (data.metrics.length) {
    const table=document.createElement('table');
    table.createCaption().textContent='39 个留出时刻 × 三摄 · 有效像素 PSNR（dB）';
    const head=table.createTHead().insertRow();
    for (const title of ['权重','左前','正前','右前','平均','SSIM 均值']) {
      const th=document.createElement('th'); th.textContent=title;head.append(th);
    }
    const body=table.createTBody();
    for (const row of data.metrics) {
      const tr=body.insertRow();
      for (const value of [row.label,...row.psnr.map(x=>x.toFixed(2)),row.ssim==null?'—':row.ssim.toFixed(4)]) tr.insertCell().textContent=value;
    }
    el('metrics').append(table);
  }
  select();
})();
