const $ = id => document.getElementById(id);
let aliran = null;
$('buka').onclick = async () => {
  try {
    aliran = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment', width: {ideal: 1920}}});
    $('video').srcObject = aliran;
    $('video').hidden = $('jepret').hidden = false;
  } catch (e) {
    alert('Kameranya tidak bisa dibuka. Pakai tombol Pilih foto saja. (' + e.message + ')');
  }
};
$('jepret').onclick = () => {
  const v = $('video'), c = document.createElement('canvas');
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  c.toBlob(b => {
    const d = new DataTransfer();
    [...$('foto').files].forEach(f => d.items.add(f));
    d.items.add(new File([b], 'kamera_' + Date.now() + '.jpg', {type: 'image/jpeg'}));
    $('foto').files = d.files;
    $('foto').dispatchEvent(new Event('change'));
  }, 'image/jpeg', 0.95);
};
