const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const REPO_ROOT = path.resolve(__dirname, '../..');
const DEFAULT_PYTHON = fs.existsSync(path.join(REPO_ROOT, 'workspace_exp', 'build-venv', 'Scripts', 'python.exe'))
  ? path.join(REPO_ROOT, 'workspace_exp', 'build-venv', 'Scripts', 'python.exe')
  : 'python';

function createOszFixture(targetPath, { bpm = 140, offset = 0, title = 'Fixture Song' } = {}) {
  return new Promise((resolve, reject) => {
    const python = process.env.MANIALAB_TEST_PYTHON || DEFAULT_PYTHON;
    const script = [
      'import io, os, struct, sys, wave, zipfile',
      'target, bpm, offset, title = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]',
      'os.makedirs(os.path.dirname(target), exist_ok=True)',
      'wav_buf = io.BytesIO()',
      'with wave.open(wav_buf, "wb") as wf:',
      '    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(22050)',
      '    wf.writeframes(struct.pack("<" + "h"*22050, *([0]*22050)))',
      'beat_len = 60000.0 / bpm',
      'osu = (f"osu file format v14\\n\\n[General]\\nAudioFilename: track.wav\\nMode: 3\\n\\n"',
      '       f"[Metadata]\\nTitle: {title}\\nTitleUnicode: {title}\\nArtist: Tester\\nArtistUnicode: Tester\\nVersion: Orig\\n\\n"',
      '       f"[Difficulty]\\nCircleSize: 7\\n\\n[TimingPoints]\\n{offset},{beat_len},4,2,0,100,1,0\\n\\n"',
      '       f"[HitObjects]\\n36,192,1000,1,0,0:0:0:0:\\n")',
      'with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:',
      '    zf.writestr("track.wav", wav_buf.getvalue())',
      '    zf.writestr("chart.osu", osu)',
    ].join('\n');
    const proc = spawn(python, ['-c', script, targetPath, String(bpm), String(offset), title], {
      cwd: REPO_ROOT,
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.once('exit', (code) => {
      if (code === 0) resolve(targetPath);
      else reject(new Error(`createOszFixture failed (${code}): ${stderr}`));
    });
  });
}

module.exports = { createOszFixture };
