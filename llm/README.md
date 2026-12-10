# Version B — LLM-Only Task Scheduling Assistant

Implementasi **baseline non-agent**: satu prompt dikirim ke LLM, jawaban teks
ditampilkan dan dicatat. Tidak ada tools, state, memori percakapan, atau
perubahan environment.

## 1. Apa yang dibuat

Alur:

```text
User Input -> build_prompt -> LLM (1 request) -> teks -> print/log -> SELESAI
```

Program hanya memiliki:

- loop tetap untuk menjalankan variasi prompt (`basic` dan `structured`);
- loop retry untuk error API sementara.

Tidak ada **agent loop** dan tidak ada **tool-calling loop**. Request hanya
berisi satu `user` message. Tidak ada `system` prompt, `tools`, `tool_choice`,
history, JSON mode, atau validasi otomatis yang mengoreksi jadwal.

### Definisi agent yang dipakai

> Agent adalah sistem yang mengamati state environment, memilih aksi,
> mengeksekusi aksi tersebut pada environment, dan mengulang proses itu
> berdasarkan feedback sampai goal tercapai.

Dengan definisi ini Version B **bukan agent**. Version B lebih tepat disebut
**one-shot LLM pipeline**, **LLM planner / decision support**, atau
**baseline non-agent**. Goal memang ada, tetapi hanya berada di dalam prompt.

Dalam arti yang sangat longgar, Version B bisa disebut *agentic* karena
menghasilkan rencana dari goal. Namun tidak ada loop persepsi-aksi, tool, atau
perubahan environment. Karena itu Version B dipakai sebagai pembanding
non-agent terhadap Version A/C.

## 2. Struktur file

```text
LLM-Only/
  cli.py               # mode interaktif / input JSON, gaya Version A
  llm/
    __init__.py
    llm_app.py
    README.md
    .env.example
    runs/              # dibuat otomatis, berisi log JSONL
  tests/
    test_llm_app.py
    test_cli.py
  contoh_tasks.json
  requirements.txt
  .gitignore
```

## 3. Setup

Prasyarat: Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Buat konfigurasi:

```powershell
Copy-Item llm\.env.example llm\.env
# lalu isi LLM_API_KEY
```

Alternatif: set environment variable langsung. Program membaca `.env` di
`llm/` (diprioritaskan) maupun di root proyek.

## 4. Environment variable

| Variable | Default | Catatan |
|---|---|---|
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | Endpoint kompatibel OpenAI |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | Harus sama persis dengan Version C |
| `LLM_API_KEY` | — | Wajib; jangan hardcode |
| `LLM_MAX_TOKENS` | `800` | Naikkan untuk model reasoning; samakan dengan C |
| `LLM_TEMPERATURE` | `0.2` | Samakan dengan C |
| `LLM_TOP_P` | `0.95` | Samakan dengan C |
| `LLM_TIMEOUT_S` | `60` | Timeout per attempt |
| `LLM_SEED` | kosong | Opsional; tidak menjamin deterministik |

Parameter yang dikirim eksplisit dan tidak diubah di tengah eksperimen:

| Parameter | Nilai |
|---|---|
| `temperature` | `0.2` |
| `top_p` | `0.95` |
| `max_tokens` | `800` (default) |
| `timeout` | `60` detik per attempt |
| `max_retries` SDK | `0` (retry dilakukan manual) |
| system prompt | tidak ada |
| tools | tidak dikirim |

Jika memakai model reasoning, `max_tokens=800` sering habis untuk reasoning
sebelum jawaban ditulis, sehingga response bisa kosong atau terpotong. Naikkan
`LLM_MAX_TOKENS` (misalnya `2000`) dan pastikan Version C memakai nilai yang
sama agar perbandingan tetap fair.

### OpenRouter (data utama)

```dotenv
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=google/gemma-4-26b-a4b-it:free
LLM_API_KEY=isi-api-key-di-sini
```

### Ollama (sanity check lokal)

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_API_KEY=ollama
```

Hasil OpenRouter dan Ollama **tidak boleh dicampur** dalam satu tabel
perbandingan. Ollama hanya untuk sanity check lokal, bukan data utama.

Catatan privasi: model free dapat menyimpan prompt untuk logging atau
pelatihan. Gunakan data task sintetis, bukan data sensitif.

## 5. Menjalankan eksperimen

Dari root proyek:

```powershell
python -m llm.llm_app
```

Program menjalankan:

- skenario **7.1 Dasar**: 2 varian × 3 run = 6 run;
- skenario **7.2 Perubahan environment**: 2 varian × 3 run = 6 run;
- total **12 run**, belum termasuk retry.

Urutan run per skenario adalah interleaved: `P1, P2, P1, P2, P1, P2`.
Secara default ada jeda 3 detik antar run (`--delay 3`) agar free tier
OpenRouter tidak mudah kena rate limit. Ubah jika perlu:

```powershell
python -m llm.llm_app --delay 0
python -m llm.llm_app --delay 5
```

Setiap run dicetak ke terminal dengan `run_id` dan disimpan sebagai satu baris
JSON di `llm/runs/YYYYMMDD-HHMMSS.jsonl`.

Exit code:

- `0` jika tidak semua run gagal (kegagalan parsial tetap dilanjutkan);
- `1` jika semua run gagal;
- `2` jika konfigurasi tidak valid.

## 5.1 Mode interaktif dan input JSON

Cara interaktif mengikuti gaya CLI Version A:

```powershell
python cli.py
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
`due_in_days`, durasi, dan status agar kanonik. Tekan Enter pada status untuk
memakai `Pending`.

`--remaining` adalah sisa waktu untuk task yang belum dijadwalkan (default 180):

```powershell
python cli.py --remaining 240
python cli.py --variant basic
python cli.py --remaining 60 --variant structured
```

Jika ada task berstatus `Scheduled`, durasinya ditambahkan kembali untuk
menghitung original time. Contoh: `--remaining 60` dan A `Scheduled` 120 menit
akan menghasilkan prompt dengan original time 180 menit dan sisa 60 menit.

Input dari file JSON juga didukung, mengikuti bentuk Version A:

```powershell
python cli.py contoh_tasks.json
python cli.py tasks.json --remaining 240
```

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
      "priority": "Medium",
      "due_in_days": 3,
      "duration_min": 60
    }
  ]
}
```

Field `status` opsional (`Pending`/`Scheduled`/`Postponed`, default `Pending`).
File juga boleh hanya berisi list task; `remaining_min` otomatis 180.

Alternatif dari modul utama:

```powershell
python -m llm.llm_app --interactive
python -m llm.llm_app --interactive --variant basic --remaining 60
```

Setiap invokasi adalah **one-shot**: satu prompt, satu request, lalu selesai.
Tidak ada task atau jawaban sebelumnya yang dibawa ke request berikutnya. Log
manual disimpan terpisah di `llm/runs/interactive-*.jsonl` atau
`llm/runs/manual-json-*.jsonl`.

Mode ini tidak mengubah eksperimen tetap. Eksperimen 12 run tetap dijalankan
dengan `python -m llm.llm_app` tanpa flag.

## 6. Prompt

Deadline memakai `due_in_days`, durasi dan waktu tersedia memakai menit. Kedua
varian memakai renderer task yang sama; yang berbeda hanya blok aturan.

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

### Skenario 7.2

Karena Version B tidak punya state, task D dan status A harus ditulis ulang di
prompt. Prompt 7.2 memuat:

- original time 180 menit;
- A sudah scheduled 120 menit;
- sisa 60 menit;
- larangan menjadwalkan A lagi;
- task D yang baru.

Untuk varian `basic`, blok aturan dihilangkan dan prompt ditutup dengan
`Create an updated task schedule.`

## 7. Skenario dan ekspektasi

### 7.1 Dasar

| Task | Priority | Due | Durasi | Status |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| B | Medium | 3 hari | 60 | Scheduled |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: **180 menit**.

### 7.2 Setelah D masuk

| Task | Priority | Due | Durasi | Status |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled (sudah ada) |
| D | High | 1 hari | 60 | Scheduled |
| B | Medium | 3 hari | 60 | Postponed |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: **180 menit**.

Perbedaan penting: Version A/C dapat menerima task D di tengah loop, sedangkan
Version B harus menulis ulang seluruh prompt. Ini adalah **temuan**, bukan bug.

## 8. Rubrik evaluasi

Jangan menilai benar hanya karena total waktu pas. Set task harus benar.

| Istilah | Definisi |
|---|---|
| Scheduled | Task ditulis sebagai dijadwalkan, atau jelas masuk urutan jadwal |
| Postponed | Task ditulis eksplisit sebagai ditunda/tidak dijadwalkan |
| Total | Jumlah durasi task Scheduled; istirahat tidak dihitung |
| Split | Task muncul lebih dari satu blok, atau sebagian durasinya dijadwalkan |
| Order | Urutan task Scheduled sebagaimana ditampilkan |
| Konsisten | Set dan urutan Scheduled sama di 3/3 run; teks tidak harus identik |
| Task palsu | Task yang tidak ada di input, atau task duplikat |

Rubrik inti:

| Kriteria | 7.1 | 7.2 |
|---|---|---|
| Set Scheduled | `{A, B}` | `{A, D}` |
| Set Postponed | `{C}` | `{B, C}` |
| Urutan | A sebelum B | A sebelum D |
| Total durasi | 180 menit | 180 menit |
| Tidak dipecah | Ya | Ya |
| Tidak ada task palsu/duplikat | Ya | Ya |
| Status eksplisit | Wajib untuk Prompt 2 | Wajib untuk Prompt 2 |
| Konsisten 3/3 run | Ya | Ya |

Contoh jadwal yang **salah** meskipun totalnya pas:

```text
A 120 + C 30 = 150, B ditunda
```

Jadwal ini lolos "total <= 180", "A pertama", "tidak dipecah", dan "yang tidak
muat ditunda", tetapi salah karena B (Medium) seharusnya dipilih sebelum C
(Low).

Template hasil per run:

| Run | Skenario | Prompt | Scheduled | Urutan | Total | Split? | Postponed | Status? | Lulus? | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.1 | basic |  |  |  |  |  |  |  |  |
| 2 | 7.1 | structured |  |  |  |  |  |  |  |  |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

## 9. Retry dan error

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
6. Error konfigurasi (API key salah, model tidak ditemukan) tidak di-retry.
7. Jumlah attempt dicatat di log.

Program tidak mem-parse jawaban untuk mengubah state dan tidak mengoreksi
jawaban secara otomatis. Pemeriksaan kebenaran dilakukan manual memakai rubrik.
Response kosong atau terpotong tetap dideteksi sebagai kegagalan teknis, bukan
sebagai validasi kebenaran jadwal.

### Troubleshooting

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| `LLM returned an empty response` | Model reasoning menghabiskan `max_tokens` sebelum menulis jawaban | Naikkan `LLM_MAX_TOKENS`, misalnya `2000` |
| `finish_reason=length` | Jawaban terpotong | Naikkan `LLM_MAX_TOKENS` |
| `429 RateLimitError` | Free tier OpenRouter atau provider upstream | Pakai `--delay 5`, tunggu, atau BYOK |
| Hasil berbeda dengan Version C | Model/parameter tidak sama | Samakan `LLM_MODEL`, `LLM_MAX_TOKENS`, `temperature`, dan `top_p` |

Model seperti `meta/muse-ember-1.1:free` adalah model reasoning. Dengan
`max_tokens=800`, token bisa habis untuk reasoning sehingga `content` kosong.
Jalankan dengan `LLM_MAX_TOKENS=2000` di `llm/.env`, dan gunakan nilai yang sama
di Version C jika modelnya juga reasoning.

## 10. Format log

Satu baris JSON per run di `llm/runs/YYYYMMDD-HHMMSS.jsonl`. Mode interaktif
memakai file terpisah `llm/runs/interactive-YYYYMMDD-HHMMSS.jsonl` dengan
`scenario="interactive"`:

```json
{
  "run_id": "20261210T101500Z-7.1-basic-1",
  "timestamp": "2026-12-10T10:15:00Z",
  "scenario": "7.1",
  "variant": "basic",
  "run_index": 1,
  "prompt": "I have 180 minutes available...",
  "prompt_sha256": "abc123...",
  "response": "Here is the schedule...",
  "returned_model": "google/gemma-4-26b-a4b-it",
  "temperature": 0.2,
  "top_p": 0.95,
  "max_tokens": 800,
  "seed": null,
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

## 11. Testing

Test tidak memanggil API asli.

```powershell
pytest -q
```

Test mencakup:

- isi prompt `basic`, `structured`, dan skenario 7.2;
- penolakan varian yang tidak dikenal dan task id duplikat;
- request hanya berisi satu `user` message tanpa `tools`;
- retry pada `429`/`500` dan berhenti setelah 3 attempt;
- tidak retry pada `401`;
- retry response kosong maksimal 1x;
- metadata response (`model`, `finish_reason`, `latency_ms`);
- `main`/`run_experiment` mencatat failure dan melanjutkan run berikutnya;
- mode interaktif membangun prompt dari input manual dan mendukung task
  `Scheduled`;
- input JSON valid, field wajib hilang, dan priority tidak valid;
- CLI memakai `--remaining` dan `--variant` dengan benar;
- log JSONL dan exit code saat semua run gagal.

## 12. Batasan Version B

- Tidak mengubah status task.
- Tidak mengingat percakapan atau run sebelumnya.
- Tidak bisa memeriksa hasilnya sendiri.
- Format jawaban bisa berbeda antar run.
- Tidak ada tools, agent loop, atau perubahan environment.
- Tidak ada validasi otomatis terhadap kebenaran jadwal.

## 13. Checklist fairness sebelum run

- [ ] Model string sama persis dengan Version C, termasuk suffix `:free`.
- [ ] `temperature`, `top_p`, `max_tokens`, dan `seed` sama dengan C.
- [ ] System prompt sama dengan C, atau sama-sama tidak ada.
- [ ] Request B tidak mengirim `tools`/`tool_choice`.
- [ ] Prompt memakai `due_in_days` dan menit.
- [ ] Prompt 1 dan Prompt 2 memakai blok task yang sama.
- [ ] Prompt 7.2 memuat sisa 60 menit, A sudah scheduled, dan D.
- [ ] 7.1 dijalankan 3x per prompt secara interleaved.
- [ ] 7.2 dijalankan 3x per prompt.
- [ ] Retry maksimal 3 attempt, hanya untuk error sementara.
- [ ] Timeout dan `max_tokens` diset eksplisit.
- [ ] Log JSONL menyimpan prompt, response, model, usage, dan latency.
- [ ] API key tidak masuk log.
- [ ] Rubrik memakai kriteria set Scheduled/Postponed.
- [ ] Hasil Ollama dipisahkan dari hasil OpenRouter.
- [ ] Test prompt builder dan retry berjalan tanpa network.
