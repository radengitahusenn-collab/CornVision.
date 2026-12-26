const tenang = matchMedia('(prefers-reduced-motion: reduce)').matches;

// angka hasil menghitung naik
document.querySelectorAll('[data-angka]').forEach(el => {
  const akhir = Number(el.dataset.angka);
  if (tenang || !akhir) return;
  const mulai = performance.now();
  const langkah = t => {
    const p = Math.min(1, (t - mulai) / 900);
    el.textContent = Math.round(akhir * (1 - Math.pow(1 - p, 3)));
    if (p < 1) requestAnimationFrame(langkah);
  };
  el.textContent = 0;
  requestAnimationFrame(langkah);
});

// pilih atau seret berkas, lalu tampilkan pratinjaunya
document.querySelectorAll('.jatuh').forEach(zona => {
  const masuk = zona.querySelector('input[type=file]');
  const lihat = zona.nextElementSibling;
  masuk.addEventListener('change', () => {
    lihat.querySelectorAll('img').forEach(i => URL.revokeObjectURL(i.src));
    lihat.replaceChildren(...[...masuk.files].slice(0, 12).map(f => {
      if (!f.type.startsWith('image/')) {
        const nama = document.createElement('span');
        nama.className = 'berkas';
        nama.textContent = f.name;
        return nama;
      }
      const img = new Image();
      img.src = URL.createObjectURL(f);
      img.alt = f.name;
      return img;
    }));
    if (masuk.files.length > 12) lihat.append(`dan ${masuk.files.length - 12} foto lagi`);
  });
  ['dragenter', 'dragover'].forEach(n => zona.addEventListener(n, e => { e.preventDefault(); zona.classList.add('aktif'); }));
  ['dragleave', 'drop'].forEach(n => zona.addEventListener(n, e => { e.preventDefault(); zona.classList.remove('aktif'); }));
  zona.addEventListener('drop', e => {
    const d = new DataTransfer();
    const boleh = masuk.accept.split(',');
    [...e.dataTransfer.files]
      .filter(f => boleh.includes(f.type) || boleh.some(x => x.startsWith('.') && f.name.toLowerCase().endsWith(x)))
      .forEach(f => d.items.add(f));
    if (d.files.length) { masuk.files = d.files; masuk.dispatchEvent(new Event('change')); }
  });
});

// layar pemindaian saat foto diproses
document.querySelectorAll('form[data-pindai]').forEach(f => f.addEventListener('submit', () => {
  document.querySelector('.memindai').hidden = false;
}));
addEventListener('pageshow', () => document.querySelectorAll('.memindai').forEach(m => m.hidden = true));

// saring kartu biji menurut keputusan
document.querySelectorAll('.saring button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.saring button').forEach(x => x.setAttribute('aria-pressed', x === b));
  document.querySelectorAll('.biji').forEach(k => k.hidden = !!b.dataset.saring && !k.classList.contains(b.dataset.saring));
}));
