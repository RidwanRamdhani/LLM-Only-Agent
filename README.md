# Version B — LLM-Only Task Scheduling Assistant

Implementasi **baseline non-agent** untuk menyusun jadwal tugas. Seluruh
keputusan diambil oleh LLM dari satu prompt; program hanya menyiapkan prompt,
mengirim satu request, lalu mencetak dan mencatat jawabannya.

Tidak ada agent loop, tool-calling, memori percakapan, atau perubahan state
environment.

## Arsitektur

```text
User Input → build_prompt → LLM (1 request) → teks → print/log → SELESAI
```

Program hanya memiliki:

- loop tetap untuk menjalankan variasi prompt (`basic` dan `structured`);
- loop retry untuk error API sementara.

Dengan definisi agent sebagai sistem yang mengamati state environment, memilih
aksi, mengeksekusi aksi, dan mengulang berdasarkan feedback, Version B **bukan
agent**. Version B lebih tepat disebut **one-shot LLM pipeline** atau **LLM
planner / decision support**.

Perbandingan singkat dengan Version A (Klasik):

| Aspek | Version A — Classical | Version B — LLM-Only |
|---|---|---|
| Pengambil keputusan | Rule engine Python | LLM dari teks prompt |
| Loop | `Observe → Decide → Act` | Tidak ada |
| State environment | Mutable, divalidasi | Tidak ada |
| Task baru di tengah proses | `env.add_task()` | Tulis ulang seluruh prompt |
| Tool / aksi terstruktur | `Action` / `Decision` | Tidak ada |
| Validasi hasil | Otomatis oleh environment | Manual memakai rubrik |

## Komponen

| Komponen | File | Tanggung jawab |
|---|---|---|
| CLI | `cli.py` | Input task interaktif atau dari JSON, lalu satu request LLM |
| Konfigurasi | `llm/llm_app.py` | `Config`, pembacaan `.env`, validasi parameter |
| Prompt builder | `llm/llm_app.py` | `build_prompt()` untuk varian `basic` dan `structured` |
| LLM client | `llm/llm_app.py` | `call_llm()`, retry, ekstraksi metadata response |
| Eksperimen | `llm/llm_app.py` | 2 skenario × 2 varian × 3 run, log JSONL |
| Contoh input | `contoh_tasks.json` | Tiga task untuk skenario 7.1 |
| Test | `tests/` | Unit test prompt, retry, config, CLI, dan logging |
| Dokumentasi lengkap | `llm/README.md` | Detail eksperimen, rubrik, dan fairness |

## Instalasi

Prasyarat: Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jika PowerShell menolak aktivasi venv, gunakan executable-nya langsung seperti
contoh di bawah, atau jalankan:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Konfigurasi

Salin template lalu isi API key:

```powershell
Copy-Item llm\.env.example llm\.env
```

```dotenv
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=google/gemma-4-26b-a4b-it:free
LLM_API_KEY=isi-api-key-di-sini
```

Program membaca `.env` di `llm/` (diprioritaskan) dan di root proyek. Environment
variable yang sudah di-set tetap menang.

| Variable | Default | Catatan |
|---|---|---|
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | Endpoint kompatibel OpenAI |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | Samakan dengan Version C saat membandingkan |
| `LLM_API_KEY` | — | Wajib; jangan hardcode |
| `LLM_MAX_TOKENS` | `800` | Naikkan untuk model reasoning |
| `LLM_TEMPERATURE` | `0.2` | Samakan dengan Version C |
| `LLM_TOP_P` | `0.95` | Samakan dengan Version C |
| `LLM_TIMEOUT_S` | `60` | Timeout per attempt |
| `LLM_SEED` | kosong | Opsional; tidak menjamin deterministik |

Contoh untuk Ollama lokal:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_API_KEY=ollama
```

Hasil OpenRouter dan Ollama **jangan dicampur** dalam satu tabel perbandingan.
Ollama hanya untuk sanity check lokal.

> Catatan privasi: model free dapat menyimpan prompt untuk logging atau
> pelatihan. Gunakan data task sintetis, bukan data sensitif.

## Cara menjalankan

Ada empat cara memakai program.

### 1. Eksperimen tetap (12 run)

```powershell
.\.venv\Scripts\python.exe -m llm.llm_app
```

Program menjalankan:

- skenario **7.1 Dasar**: 2 varian × 3 run = 6 run;
- skenario **7.2 Perubahan environment**: 2 varian × 3 run = 6 run;
- total **12 run**, belum termasuk retry.

Urutan run per skenario adalah interleaved: `basic, structured, basic,
structured, basic, structured`. Jeda default 3 detik antar run untuk menghindari
rate limit free tier:

```powershell
.\.venv\Scripts\python.exe -m llm.llm_app --delay 0
.\.venv\Scripts\python.exe -m llm.llm_app --delay 5
```

Exit code:

- `0` jika tidak semua run gagal;
- `1` jika semua run gagal;
- `2` jika konfigurasi atau argumen tidak valid.

### 2. Mode interaktif

```powershell
.\.venv\Scripts\python.exe cli.py
```

Alur input:

```text
Masukkan task satu per satu. ID kosong = selesai.

ID task (kosong=selesai): A
Nama task: Laporan mingguan
Priority [High/Medium/Low] (Medium): High
Due in days (0): 1
Duration (minutes): 120
Status [Pending/Scheduled/Postponed] (Pending):
  + task A ditambahkan

ID task (kosong=selesai):
```

`Nama task` hanya untuk tampilan; prompt tetap memakai id, priority,
`due_in_days`, durasi, dan status. Tekan Enter pada status untuk memakai
`Pending`.

Opsi:

```powershell
# sisa waktu untuk task Pending (default 180 menit)
.\.venv\Scripts\python.exe cli.py --remaining 240

# pilih varian prompt (default structured)
.\.venv\Scripts\python.exe cli.py --variant basic
.\.venv\Scripts\python.exe cli.py --remaining 60 --variant structured
```

Mode interaktif juga bisa dijalankan lewat modul utama:

```powershell
.\.venv\Scripts\python.exe -m llm.llm_app --interactive
.\.venv\Scripts\python.exe -m llm.llm_app --interactive --variant basic --remaining 60
```

Setiap invokasi tetap **one-shot**: satu prompt, satu request, lalu selesai.
Tidak ada task atau jawaban sebelumnya yang dibawa ke request berikutnya.

### 3. Input dari file JSON

```powershell
.\.venv\Scripts\python.exe cli.py contoh_tasks.json
.\.venv\Scripts\python.exe cli.py tasks.json --remaining 240
```

Bentuk file yang diterima:

```json
{
  "remaining_min": 180,
  "tasks": [
    {
      "id": "A",
      "name": "Laporan mingguan",
      "priority": "High",
      "due_in_days": 1,
      "duration_min": 120
    },
    {
      "id": "B",
      "name": "Review kode",
      "priority": "Medium",
      "due_in_days": 3,
      "duration_min": 60
    }
  ]
}
```

File juga boleh hanya berisi list task; `remaining_min` otomatis 180:

```json
[
  {
    "id": "A",
    "priority": "High",
    "due_in_days": 1,
    "duration_min": 120
  }
]
```

Field yang dikenali:

| Field | Wajib | Arti |
|---|---|---|
| `id` | ya | id unik task |
| `name` | tidak | nama untuk tampilan; default = `id` |
| `priority` | tidak | `High`, `Medium`, atau `Low`; default `Medium` |
| `due_in_days` | ya | tenggat dalam hari, `>= 0` |
| `duration_min` | ya | durasi dalam menit, `> 0` |
| `status` | tidak | `Pending`, `Scheduled`, atau `Postponed`; default `Pending` |

`remaining_min` adalah sisa waktu untuk task yang belum dijadwalkan. Jika ada
task berstatus `Scheduled`, durasinya ditambahkan kembali untuk menghitung
original time. Contoh: `--remaining 60` dengan task A `Scheduled` selama 120
menit menghasilkan prompt dengan original time 180 menit dan sisa 60 menit.

### 4. Dari kode Python

```python
from dotenv import load_dotenv

from llm.llm_app import Config, Task, build_prompt, call_llm

load_dotenv("llm/.env")
config = Config.from_env()

tasks = (
    Task(id="A", priority="High", due_in_days=1, duration_min=120),
    Task(id="B", priority="Medium", due_in_days=3, duration_min=60),
    Task(id="C", priority="Low", due_in_days=7, duration_min=30),
)

prompt = build_prompt("structured", tasks, 180)
response = call_llm(prompt, config)

print(response.text)
print(response.model, response.finish_reason, response.attempts)
```

## Prompt

Kedua varian memakai data task yang sama. Yang berbeda hanya blok aturan.

### Prompt 1 — basic

```text
I have 180 minutes available.

Tasks:
- A: priority=High, due_in_days=1, duration_min=120
- B: priority=Medium, due_in_days=3, duration_min=60
- C: priority=Low, due_in_days=7, duration_min=30

Create a task schedule.
```

### Prompt 2 — structured

```text
I have 180 minutes available.

Tasks:
- A: priority=High, due_in_days=1, duration_min=120
- B: priority=Medium, due_in_days=3, duration_min=60
- C: priority=Low, due_in_days=7, duration_min=30

Rules:
1. Order tasks by priority (High > Medium > Low), then by earliest deadline.
2. Do not split a task; each task must appear exactly once as one continuous block.
3. The total scheduled duration must not exceed 180 minutes.
4. Postpone any task that does not fit into the available time.
5. Do not invent tasks.

Show the task order, duration, and status (Scheduled/Postponed) in a table.
```

Skenario 7.2 memakai prompt yang ditulis ulang: original time 180 menit, A
sudah scheduled 120 menit, sisa 60 menit, larangan menjadwalkan A lagi, dan
task D yang baru. Version B tidak punya state, sehingga informasi ini harus ada
di prompt.

## Skenario dan ekspektasi

### 7.1 Dasar

| Task | Priority | Due | Durasi | Status yang diharapkan |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| B | Medium | 3 hari | 60 | Scheduled |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: **180 menit**.

### 7.2 Setelah D masuk

| Task | Priority | Due | Durasi | Status yang diharapkan |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled (sudah ada) |
| D | High | 1 hari | 60 | Scheduled |
| B | Medium | 3 hari | 60 | Postponed |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: **180 menit**.

Perbedaan penting: Version A/C dapat menerima task D di tengah loop, sedangkan
Version B harus menulis ulang seluruh prompt. Ini adalah **temuan**, bukan bug.

## Contoh output

### Eksperimen tetap

```text
Log file: C:\...\llm\runs\20261210-101500.jsonl
Model: google/gemma-4-26b-a4b-it:free | temperature=0.2 | top_p=0.95 | max_tokens=800
Planned runs: 12 (2 variants x 3 runs per scenario)
[20261210T101503Z-7.1-basic-1] OK scenario=7.1 variant=basic run=1 model=... finish=stop attempts=1 latency=1234ms
[20261210T101506Z-7.1-structured-1] OK scenario=7.1 variant=structured run=1 model=... finish=stop attempts=1 latency=1102ms
...
Completed 12/12 runs: 12 ok, 0 failed
```

### CLI interaktif

```text
=== Prompt ===
I have 180 minutes available.

Tasks:
- A: priority=High, due_in_days=1, duration_min=120
- B: priority=Medium, due_in_days=3, duration_min=60
- C: priority=Low, due_in_days=7, duration_min=30

Rules:
...
=== End prompt ===

=== Jawaban LLM ===
| Order | Task | Priority | Duration | Status |
|---|---|---|---|---|
| 1 | A | High | 120 | Scheduled |
| 2 | B | Medium | 60 | Scheduled |
| 3 | C | Low | 30 | Postponed |

Total scheduled: 180 / 180 minutes
=== End jawaban ===
model=google/gemma-4-26b-a4b-it finish=stop attempts=1 latency=1450ms
Log file: C:\...\llm\runs\interactive-YYYYMMDD-HHMMSS.jsonl
```

Jawaban LLM bisa berbeda antar run. Program **tidak** mem-parse atau mengoreksi
jadwal; kebenaran dinilai manual memakai rubrik di `llm/README.md`.

## Log

Setiap run disimpan sebagai satu baris JSON di `llm/runs/`:

- `YYYYMMDD-HHMMSS.jsonl` untuk eksperimen tetap;
- `interactive-YYYYMMDD-HHMMSS.jsonl` untuk mode interaktif;
- `manual-json-YYYYMMDD-HHMMSS.jsonl` untuk input JSON lewat CLI.

Contoh record:

```json
{
  "run_id": "20261210T101503Z-7.1-basic-1",
  "scenario": "7.1",
  "variant": "basic",
  "run_index": 1,
  "prompt": "I have 180 minutes available...",
  "response": "Here is the schedule...",
  "returned_model": "google/gemma-4-26b-a4b-it",
  "latency_ms": 1234,
  "prompt_tokens": 123,
  "completion_tokens": 456,
  "finish_reason": "stop",
  "attempts": 1,
  "error": null
}
```

API key tidak pernah ditulis ke log. Response mentah disimpan apa adanya agar
bisa dinilai ulang.

## Retry dan error

| Kondisi | Retry? | Tindakan |
|---|---|---|
| `408`, `429`, `500`, `502`, `503`, `504` | Ya | Backoff eksponensial + jitter |
| Timeout / connection error | Ya | Backoff eksponensial + jitter |
| `400`, `401`, `403`, `404`, `422` | Tidak | Fail fast, pesan error jelas |
| Response kosong | Ya, maksimal 1x | Dicatat sebagai content failure |
| `finish_reason=length` | Tidak | Dicatat sebagai truncated response |
| Semua attempt gagal | Tidak | Dicatat, lanjut ke run berikutnya |

Aturan:

1. Maksimal **3 attempt total** (1 initial + 2 retry).
2. Backoff sekitar 2 detik lalu 4 detik, ditambah jitter kecil.
3. Header `Retry-After` dihormati jika tersedia.
4. Timeout 60 detik per attempt.
5. `max_retries=0` pada SDK agar retry tidak berlipat.
6. Error konfigurasi tidak di-retry.
7. Jumlah attempt dicatat di log.

### Troubleshooting

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| `LLM returned an empty response` | Model reasoning menghabiskan `max_tokens` | Naikkan `LLM_MAX_TOKENS`, misalnya `2000` |
| `finish_reason=length` | Jawaban terpotong | Naikkan `LLM_MAX_TOKENS` |
| `429 RateLimitError` | Free tier OpenRouter | Pakai `--delay 5`, tunggu, atau BYOK |
| Hasil berbeda dengan Version C | Model/parameter tidak sama | Samakan model, `max_tokens`, `temperature`, dan `top_p` |

## Menjalankan test

Test tidak memanggil API asli.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Cakupan test:

- isi prompt `basic`, `structured`, dan skenario 7.2;
- penolakan varian tidak dikenal dan task id duplikat;
- request hanya berisi satu `user` message tanpa `tools`;
- retry pada `429`/`500` dan berhenti setelah 3 attempt;
- tidak retry pada `401`;
- retry response kosong maksimal 1x;
- metadata response (`model`, `finish_reason`, `latency_ms`);
- eksperimen mencatat failure dan melanjutkan run berikutnya;
- mode interaktif dan input JSON;
- CLI memakai `--remaining` dan `--variant` dengan benar;
- log JSONL dan exit code saat semua run gagal.

## Batasan

- Tidak mengubah status task.
- Tidak mengingat percakapan atau run sebelumnya.
- Tidak bisa memeriksa hasilnya sendiri.
- Format jawaban bisa berbeda antar run.
- Tidak ada tools, agent loop, atau perubahan environment.
- Tidak ada validasi otomatis terhadap kebenaran jadwal.
- Hasil Ollama harus dipisahkan dari hasil OpenRouter.

## Struktur proyek

```text
LLM-Only/
  README.md              # dokumen ini
  cli.py                 # mode interaktif / input JSON, gaya Version A
  contoh_tasks.json
  requirements.txt
  llm/
    __init__.py
    llm_app.py           # config, prompt, retry, logging, eksperimen
    README.md            # detail eksperimen, rubrik, fairness
    .env.example
    runs/                # dibuat otomatis, berisi log JSONL
  tests/
    test_llm_app.py
    test_cli.py
```

## Dokumen terkait

- `llm/README.md` — detail prompt, rubrik evaluasi, format log, dan checklist
  fairness sebelum membandingkan dengan Version C.
- `docs/desain_B_llm_only.txt` — dokumen desain awal Version B.
- `docs/perbaikan.md` — catatan perbaikan desain dan hardening.
