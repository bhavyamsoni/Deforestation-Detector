/* Subtle, non-intrusive UI interactions */
(function () {
  // Subtle ambient background drift
  const canvas = document.getElementById('ambient-canvas');
  if (canvas) {
    const ctx = canvas.getContext('2d');
    let w = (canvas.width = window.innerWidth);
    let h = (canvas.height = window.innerHeight);
    window.addEventListener('resize', () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    });

    const dots = Array.from({ length: 28 }, () => ({
      x: Math.random() * w,
      y: Math.random() * h,
      vx: (Math.random() - 0.5) * 0.18,
      vy: (Math.random() - 0.5) * 0.18,
      r: Math.random() * 1.2 + 0.6,
    }));

    function frame() {
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = 'rgba(52, 211, 153, 0.35)';
      for (const d of dots) {
        d.x += d.vx;
        d.y += d.vy;
        if (d.x < 0 || d.x > w) d.vx *= -1;
        if (d.y < 0 || d.y > h) d.vy *= -1;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fill();
      }
      requestAnimationFrame(frame);
    }
    frame();
  }

  // Range slider value sync
  document.querySelectorAll('[data-range-target]').forEach((input) => {
    const target = document.getElementById(input.getAttribute('data-range-target'));
    if (!target) return;
    const sync = () => { target.textContent = input.value; };
    input.addEventListener('input', sync);
    sync();
  });

  // Preset bbox autofill
  const presetSelect = document.getElementById('preset-select');
  const bboxInput = document.getElementById('custom-bbox-input');
  const presets = {
    kodagu: '75.65, 12.15, 75.80, 12.30',
    wayanad: '76.00, 11.60, 76.15, 11.75',
    chikmagalur: '75.60, 13.25, 75.75, 13.40',
  };
  if (presetSelect && bboxInput) {
    presetSelect.addEventListener('change', () => {
      if (presets[presetSelect.value]) {
        bboxInput.value = presets[presetSelect.value];
      }
    });
  }

  // Subtle top loading bar on submit
  const bar = document.getElementById('loading-bar');
  document.querySelectorAll('form[data-loading="true"]').forEach((form) => {
    form.addEventListener('submit', () => {
      if (bar) bar.classList.add('active');
      const btn = form.querySelector('button[type="submit"]');
      if (btn) {
        btn.disabled = true;
        btn.textContent = btn.getAttribute('data-busy') || 'Running...';
      }
    });
  });

  // Subtle count-up on metrics
  document.querySelectorAll('[data-count]').forEach((el) => {
    const target = parseFloat(el.getAttribute('data-count'));
    const suffix = el.getAttribute('data-suffix') || '';
    const decimals = parseInt(el.getAttribute('data-decimals') || '0', 10);
    if (Number.isNaN(target)) return;
    const start = performance.now();
    const duration = 450;
    function step(now) {
      const p = Math.min(1, (now - start) / duration);
      const val = target * (1 - Math.pow(1 - p, 3));
      el.textContent = val.toLocaleString(undefined, {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      }) + suffix;
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });

  // Info modal
  const modal = document.getElementById('info-modal');
  const openBtn = document.getElementById('open-info');
  const closeBtn = document.getElementById('close-info');
  if (modal && openBtn && closeBtn) {
    openBtn.addEventListener('click', () => modal.classList.add('open'));
    closeBtn.addEventListener('click', () => modal.classList.remove('open'));
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.classList.remove('open');
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') modal.classList.remove('open');
    });
  }
})();
