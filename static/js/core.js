/* Shared fetch, CSRF token, formatting and toast utilities for ManiaLab 3.0. */
(function (root) {
  'use strict';

  function getToken() {
    const meta = document.querySelector('meta[name="manialab-token"]');
    return meta ? meta.getAttribute('content') || '' : '';
  }

  async function apiJson(url, options) {
    const opts = Object.assign({ method: 'GET' }, options || {});
    const headers = Object.assign({}, opts.headers || {});
    if (opts.method !== 'GET') {
      headers['X-ManiaLab-Token'] = getToken();
    }
    if (opts.json !== undefined) {
      headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(opts.json);
      delete opts.json;
    }
    opts.headers = headers;
    const response = await fetch(url, opts);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || `请求失败 (${response.status})`);
    }
    return data;
  }

  function showToast(message, kind) {
    const el = document.getElementById('toastBanner');
    if (!el) return;
    el.textContent = message;
    el.className = 'toast' + (kind === 'error' ? ' toast-error' : kind === 'ok' ? ' toast-ok' : '');
    if (showToast._timer) clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      el.classList.add('hidden');
    }, kind === 'error' ? 7000 : 4000);
  }

  function formatTime(ms) {
    const total = Math.max(0, Math.round(Number(ms) || 0));
    const minutes = Math.floor(total / 60000);
    const seconds = Math.floor((total % 60000) / 1000);
    return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function triggerDownload(url, fallbackName) {
    const a = document.createElement('a');
    a.href = url;
    if (fallbackName) a.download = fallbackName;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function _filenameFromDisposition(header, fallbackName) {
    if (!header) return fallbackName;
    const utf8Match = header.match(/filename\*\s*=\s*UTF-8''([^;\r\n]+)/i);
    if (utf8Match) {
      try {
        const decoded = decodeURIComponent(utf8Match[1].trim().replace(/^"(.*)"$/, '$1'));
        if (decoded) return decoded;
      } catch (_err) {
        // Ignore malformed RFC 5987 encoding and fall back.
      }
    }
    const quotedMatch = header.match(/filename\s*=\s*"([^"]+)"/i);
    if (quotedMatch && quotedMatch[1]) return quotedMatch[1];
    const bareMatch = header.match(/filename\s*=\s*([^;\r\n]+)/i);
    if (bareMatch && bareMatch[1]) return bareMatch[1].trim();
    return fallbackName;
  }

  async function downloadBlob(url, options, fallbackName) {
    const opts = Object.assign({ method: 'GET' }, options || {});
    const headers = Object.assign({}, opts.headers || {});
    if (opts.method !== 'GET') {
      headers['X-ManiaLab-Token'] = getToken();
    }
    if (opts.json !== undefined) {
      headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(opts.json);
      delete opts.json;
    }
    opts.headers = headers;
    const response = await fetch(url, opts);
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.error || `导出失败 (${response.status})`);
    }
    const resolvedName = _filenameFromDisposition(
      response.headers.get('Content-Disposition'),
      fallbackName,
    );
    const blob = await response.blob();
    const objUrl = URL.createObjectURL(blob);
    triggerDownload(objUrl, resolvedName);
    setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
  }

  async function pollJob(jobId, onProgress) {
    let retries = 0;
    const maxRetries = 6;
    while (true) {
      let job;
      try {
        job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        retries = 0;
      } catch (err) {
        const msg = String(err?.message || '');
        const isTransient = err instanceof TypeError || /Failed to fetch|NetworkError|502|503|504/i.test(msg);
        if (isTransient && retries < maxRetries) {
          retries += 1;
          showToast(`连接短暂波动，正在自动重连 (${retries}/${maxRetries})…`, 'info');
          await new Promise((r) => setTimeout(r, 800 * retries));
          continue;
        }
        throw err;
      }
      if (typeof onProgress === 'function') onProgress(job);
      if (job.status === 'done' || job.status === 'error' || job.status === 'cancelled') {
        return job;
      }
      await new Promise((r) => setTimeout(r, 450));
    }
  }

  function bindDropzone(labelEl, inputEl, onFiles) {
    if (!labelEl || !inputEl) return;
    inputEl.addEventListener('change', () => {
      if (inputEl.files && inputEl.files.length) {
        onFiles(Array.from(inputEl.files));
        inputEl.value = '';
      }
    });
    labelEl.addEventListener('dragover', (e) => {
      e.preventDefault();
      labelEl.classList.add('dragover');
    });
    labelEl.addEventListener('dragleave', () => labelEl.classList.remove('dragover'));
    labelEl.addEventListener('drop', (e) => {
      e.preventDefault();
      labelEl.classList.remove('dragover');
      if (e.dataTransfer && e.dataTransfer.files.length) {
        onFiles(Array.from(e.dataTransfer.files));
      }
    });
  }

  root.MLCore = {
    getToken,
    apiJson,
    showToast,
    formatTime,
    formatBytes,
    triggerDownload,
    downloadBlob,
    pollJob,
    bindDropzone,
  };
})(window);
