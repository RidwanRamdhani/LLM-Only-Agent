# Perbaikan Desain B — LLM-Only

Dokumen ini berisi perbaikan yang perlu dilakukan pada
`desain_B_llm_only.txt` sebelum implementasi dan sebelum hasilnya
dibandingkan dengan Version C.

Fokus perbaikan adalah **metodologi eksperimen**, bukan menambah
kemampuan baru ke Version B. Version B harus tetap one-shot, tanpa
tools, tanpa state, dan tanpa validasi otomatis.

---

## 1. Ringkasan

Desain awal sudah benar secara konsep:

- alur one-shot `prompt -> LLM -> teks` jelas;
- goal hanya berada di prompt;
- ada dua varian prompt untuk menguji pengaruh kualitas instruksi;
- ada rencana 3 run untuk melihat konsistensi;
- batasan Version B ditulis dengan jujur.

Yang belum cukup adalah sisi **fairness**, **rubrik penilaian**,
**reproducibility**, dan **penanganan error**. Tanpa perbaikan ini,
hasil perbandingan dengan Version C bisa dipertanyakan.

Model yang dipakai sudah valid:

- `google/gemma-4-26b-a4b-it:free` tersedia di OpenRouter
  (canonical slug `google/gemma-4-26b-a4b-it-20260403`);
- `qwen3:8b` tersedia di Ollama.

### 1.1 Catatan tentang klaim "bukan agent"

Klaim "Version B bukan agent" benar atau tidak tergantung definisi.
Karena itu jangan menulis klaim absolut tanpa mendefinisikan istilahnya
lebih dulu.

**Definisi arsitektural yang disarankan:**

> Agent adalah sistem yang mengamati state environment, memilih aksi,
> mengeksekusi aksi tersebut pada environment, dan mengulang proses itu
> berdasarkan feedback sampai goal tercapai.

Dengan definisi ini, Version B **bukan agent**:

| Properti | Version B |
|---|---|
| Environment mutable | Tidak ada; task hanya ada di prompt |
| Persepsi setelah request | Tidak ada |
| Aksi pada environment | Tidak ada; output hanya teks |
| Feedback loop | Tidak ada |
| Tool use | Tidak ada |
| Memori/state | Tidak ada |
| Goal | Ada, tetapi hanya di prompt |

Version B lebih tepat disebut:

- **one-shot LLM pipeline**;
- **LLM planner / decision support**, karena hanya menghasilkan rencana;
- **baseline non-agent**.

**Definisi longgar:** kalau "agent" diartikan sebagai "sistem yang
menerima goal dan menghasilkan output secara otonom", maka B bisa
disebut agent. Masalahnya, definisi ini terlalu luas: kalkulator atau
search engine juga bisa masuk, dan perbedaan A/B/C jadi kabur. Yang
membedakan A/C dari B bukan kemampuan menghasilkan rencana, melainkan
**loop aksi-feedback terhadap environment**.

**Cara aman menulis di laporan:**

> Version B adalah aplikasi LLM one-shot yang goal-directed. Dalam arti
> luas, ia bisa disebut agentic karena menghasilkan rencana dari goal.
> Namun dalam pengertian arsitektural, B bukan agent otonom: tidak ada
> loop persepsi-aksi, tool, atau perubahan environment. Karena itu B
> dipakai sebagai baseline non-agent.

Dengan rumusan ini, klaim tetap benar baik dosen memakai definisi
sempit maupun luas. Yang penting: **definisikan agent di awal laporan
dan pakai definisi itu secara konsisten**.

---

## 2. Prioritas Perbaikan

| Prioritas | Item | Alasan |
|---|---|---|
| P0 | Samakan konfigurasi B dan C | Perbandingan harus mengisolasi arsitektur, bukan model/parameter |
| P0 | Perbaiki rubrik evaluasi | Rubrik lama bisa meloloskan jadwal yang salah |
| P0 | Kanonikkan prompt | `due tomorrow` dan campuran jam/menit rawan inkonsisten |
| P0 | Tulis prompt skenario 7.2 secara eksplisit | Ini inti pengujian kekurangan Version B |
| P0 | Tentukan kebijakan retry secara operasional | "Maksimal 2 kali" masih ambigu |
| P0 | Simpan log setiap run | Tabel hasil harus bisa diaudit |
| P1 | Buat `build_prompt` benar-benar generatif | Agar 7.2 tidak perlu edit kode |
| P1 | Definisikan kontrak `call_llm` | Memisahkan teks jawaban dan metadata run |
| P1 | Set timeout dan `max_tokens` | Menghindari request menggantung dan jawaban terpotong |
| P1 | Tambahkan test tanpa network | Prompt builder dan retry bisa diuji murah |
| P2 | Rapikan wording dan dokumentasi | Menghindari klaim yang kontradiktif |

---

## 3. Perbaikan per Bagian

### 3.1 Ringkasan dan Arsitektur

**Masalah:** kalimat "tidak ada tools, loop, atau perubahan
environment" kontradiktif dengan adanya loop varian dan loop retry.

**Perbaikan:** tegaskan yang tidak ada adalah **agent loop** dan
**tool-calling loop**, bukan semua bentuk loop program.

Teks pengganti yang disarankan:

> Aplikasi melakukan satu kali inferensi LLM dari sebuah prompt lalu
> menampilkan jawabannya. Tidak ada agent loop, tool call, memori
> percakapan, atau perubahan environment. Program hanya memiliki loop
> tetap untuk menjalankan variasi prompt dan loop retry saat terjadi
> error API. Ini bukan agent otonom, melainkan baseline LLM one-shot
> yang dipakai sebagai pembanding.

Arsitektur:

```text
User Input -> build_prompt -> LLM (1 request) -> teks -> print/log -> SELESAI
```

Detail request:

```python
messages = [{"role": "user", "content": prompt}]
tools = None
```

Tidak ada history, tidak ada `assistant` message sebelumnya, dan tidak
ada `tools`/`tool_choice` di request.

Jika Version C memakai system prompt, Version B harus memakai system
prompt yang sama. Jika Version C tidak memakai system prompt, tulis
secara eksplisit bahwa Version B juga tidak memakainya.

---

### 3.2 Model dan Konfigurasi

**Masalah:** "model dan temperature sama" belum cukup untuk
perbandingan yang fair.

**Perbaikan:** samakan seluruh parameter yang memengaruhi output.

| Parameter | Nilai | Catatan |
|---|---|---|
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter default |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | Harus sama persis dengan C, termasuk `:free` |
| `LLM_API_KEY` | dari environment | Jangan hardcode |
| `temperature` | `0.2` | Sama dengan C |
| `top_p` | `0.95` | Set eksplisit, jangan bergantung default provider |
| `max_tokens` | `800` | Cukup untuk tabel jadwal, sama dengan C |
| `seed` | opsional | Isi jika didukung; jangan anggap deterministik |
| `timeout` | `60` detik per attempt | Request tidak boleh menggantung |
| `max_retries` SDK | `0` | Retry dilakukan manual agar tidak dobel |
| `system prompt` | tidak ada, atau sama dengan C | Pilih salah satu dan tulis |
| `tools` | tidak dikirim | Version B harus tetap LLM-only |

Aturan fairness:

1. Gunakan string model yang sama persis dengan Version C.
2. Gunakan endpoint yang sama untuk hasil utama. Jangan mencampur
   hasil OpenRouter dan Ollama dalam satu tabel.
3. Ollama hanya untuk sanity check lokal, bukan data utama.
4. Jangan memakai JSON mode atau structured output di B saja.
5. Jangan mengirim `tools` di B.
6. Jangan mengubah prompt, model, atau parameter di tengah eksperimen.
7. Catat model yang benar-benar mengembalikan response.

Jika Version C hanya memakai satu user prompt, bandingkan C dengan
**Prompt 2**. Prompt 1 adalah eksperimen tambahan tentang kualitas
instruksi, bukan perbandingan arsitektur.

Contoh `.env.example`:

```dotenv
# OpenRouter
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=google/gemma-4-26b-a4b-it:free
LLM_API_KEY=isi-api-key-di-sini

# Ollama (alternatif lokal, jangan dicampur dengan hasil OpenRouter)
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_MODEL=qwen3:8b
# LLM_API_KEY=ollama
```

Catatan privasi: model free dapat menyimpan prompt untuk logging atau
pelatihan. Gunakan data task sintetis, bukan data sensitif.

---

### 3.3 Komponen dan Kontrak Fungsi

**Masalah:** `call_llm(prompt)` hanya mengembalikan teks, padahal
eksperimen membutuhkan metadata run. `main()` juga belum menjelaskan
perilaku saat satu run gagal.

**Perbaikan:** gunakan kontrak berikut.

```python
from dataclasses import dataclass
from typing import Literal, Sequence

Variant = Literal["basic", "structured"]

@dataclass(frozen=True)
class Task:
    id: str
    priority: Literal["High", "Medium", "Low"]
    due_in_days: int
    duration_min: int

@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    attempts: int
    raw: dict


def build_prompt(
    variant: Variant,
    tasks: Sequence[Task],
    available_min: int,
) -> str:
    ...


def call_llm(prompt: str, config: Config) -> LLMResponse:
    ...


def main() -> int:
    ...
```

Ketentuan:

- `build_prompt` memvalidasi `variant`; nilai selain `basic`/`structured`
  harus error.
- `build_prompt` memakai **satu renderer task** yang sama untuk kedua
  varian. Yang berbeda hanya blok aturan.
- `call_llm` melakukan satu logical call, dengan maksimal 3 attempt
  sesuai kebijakan retry.
- `main` menjalankan `2 varian x 3 run` per skenario, menangkap error
  per run, mencatat failure, lalu melanjutkan run berikutnya.
- Jika semua run gagal, `main` mengembalikan exit code non-zero.
- Gunakan `if __name__ == "__main__": raise SystemExit(main())`.
- Version B tidak perlu mengimpor `environment.Environment`. Jika ingin
  menyamakan skema data, cukup samakan bentuk `Task`, bukan state
  mutable-nya.

Struktur file minimal:

```text
LLM-Only/
  llm/
    llm_app.py
    README.md
    .env.example
  tests/
    test_llm_app.py
  requirements.txt
  .gitignore
```

Jika tetap ingin satu file, tidak masalah. Yang penting kontrak fungsi
dan pemisahan tanggung jawabnya jelas.

---

### 3.4 Prompt

**Masalah:** prompt awal memakai `due tomorrow` dan mencampur jam
dengan menit. Ini bisa menghasilkan interpretasi berbeda antar run.
Selain itu, contoh prompt masih hardcode A/B/C.

**Perbaikan:** gunakan representasi kanonik:

- deadline dalam `due_in_days`;
- durasi dan waktu tersedia dalam menit;
- blok task sama untuk kedua varian;
- hanya aturan yang berbeda.

#### Renderer task

```text
- A: priority=High, due_in_days=1, duration_min=120
- B: priority=Medium, due_in_days=3, duration_min=60
- C: priority=Low, due_in_days=7, duration_min=30
```

#### Prompt 1 — basic

```text
I have {available_min} minutes available.

Tasks:
{tasks}

Create a task schedule.
```

Contoh hasil render:

```text
I have 180 minutes available.

Tasks:
- A: priority=High, due_in_days=1, duration_min=120
- B: priority=Medium, due_in_days=3, duration_min=60
- C: priority=Low, due_in_days=7, duration_min=30

Create a task schedule.
```

Prompt 1 sengaja tidak memuat aturan urutan, status, atau larangan
memecah task. Tujuannya agar perilaku default LLM terlihat.

#### Prompt 2 — structured

```text
I have {available_min} minutes available.

Tasks:
{tasks}

Rules:
1. Order tasks by priority (High > Medium > Low), then by earliest deadline.
2. Do not split a task; each task must appear exactly once as one continuous block.
3. The total scheduled duration must not exceed {available_min} minutes.
4. Postpone any task that does not fit into the available time.
5. Do not invent tasks.

Show the task order, duration, and status (Scheduled/Postponed) in a table.
```

Jangan menulis Prompt 2 sebagai "Prompt 1 + tambahan". Tulis teks
lengkapnya agar tidak ada instruksi ganda atau ambigu.

#### Prompt skenario 7.2

Skenario 7.2 harus ditulis eksplisit karena Version B tidak punya state.

```text
The original available time was 180 minutes.
A is already scheduled for 120 minutes, so 60 minutes remain.
Do not schedule A again.

Tasks:
- A: priority=High, due_in_days=1, duration_min=120, status=Scheduled
- B: priority=Medium, due_in_days=3, duration_min=60, status=Pending
- C: priority=Low, due_in_days=7, duration_min=30, status=Pending
- D: priority=High, due_in_days=1, duration_min=60, status=Pending

Rules:
1. Keep A scheduled; do not schedule it again.
2. Order remaining tasks by priority, then by earliest deadline.
3. Do not split a task.
4. Total scheduled duration including A must not exceed 180 minutes.
5. Only 60 minutes remain; postpone tasks that cannot fit.
6. Do not invent tasks.

Show the full schedule including A, and mark each task Scheduled/Postponed.
```

Untuk varian basic di 7.2, gunakan blok task dan kalimat state yang
sama, tetapi tanpa blok `Rules`:

```text
The original available time was 180 minutes.
A is already scheduled for 120 minutes, so 60 minutes remain.
Do not schedule A again.

Tasks:
...

Create an updated task schedule.
```

Yang penting: informasi "sisa 60 menit" dan "A jangan dijadwalkan lagi"
harus ada di prompt. Tanpa itu, model bisa menghitung ulang 180 menit
dan menduplikasi A.

---

### 3.5 Skenario Uji

#### 7.1 Dasar

- 2 varian prompt x 3 run = **6 run**.
- Urutkan secara interleaved agar tidak bias waktu atau rate limit:
  `P1, P2, P1, P2, P1, P2`.
- Task: A (High, 1 hari, 120), B (Medium, 3 hari, 60),
  C (Low, 7 hari, 30).
- Waktu tersedia: 180 menit.

Ekspektasi:

| Task | Priority | Due | Durasi | Status |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| B | Medium | 3 hari | 60 | Scheduled |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: 180 menit.

#### 7.2 Perubahan environment

- 2 varian prompt x 3 run = **6 run**.
- Total seluruh eksperimen menjadi **12 run**, belum termasuk retry.
- Jika waktu terbatas dan 7.2 hanya dijalankan 1x per prompt, jangan
  klaim konsistensi untuk 7.2. Lebih baik tetap 3x.

Ekspektasi:

| Task | Priority | Due | Durasi | Status |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled (sudah ada) |
| D | High | 1 hari | 60 | Scheduled |
| B | Medium | 3 hari | 60 | Postponed |
| C | Low | 7 hari | 30 | Postponed |

Total durasi terjadwal: 180 menit.

Catatan penting untuk laporan: Version A dapat menerima task D di
tengah loop, sedangkan Version B harus menulis ulang seluruh prompt.
Perbedaan ini adalah **temuan**, bukan bug. Jelaskan di bagian
pembahasan.

---

### 3.6 Rubrik Evaluasi

**Masalah:** kriteria lama bisa meloloskan jadwal yang salah.

Contoh jadwal salah yang lolos kriteria lama:

```text
A 120 + C 30 = 150, B ditunda
```

Jadwal ini lolos "total <= 180", "A pertama", "tidak dipecah", dan
"yang tidak muat ditunda", tetapi salah karena B (Medium) seharusnya
dipilih sebelum C (Low).

**Perbaikan:** tambahkan kriteria **set task yang dijadwalkan**.

Definisi:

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

Catatan:

- "A dijadwalkan pertama" adalah kriteria urutan/kualitas. Untuk
  Prompt 2 ini syarat; untuk Prompt 1 ini indikator kualitas, karena
  Prompt 1 memang tidak meminta prioritas.
- Untuk Prompt 1, C yang hilang dari jawaban bisa dicatat sebagai
  "tidak eksplisit ditunda". Untuk Prompt 2, C harus eksplisit
  `Postponed`.
- Jangan menganggap jawaban benar hanya karena total waktunya pas.
  Set task harus benar.

Template tabel hasil per run:

| Run | Skenario | Prompt | Scheduled | Urutan | Total | Split? | Postponed | Status? | Lulus? | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.1 | basic |  |  |  |  |  |  |  |  |
| 2 | 7.1 | structured |  |  |  |  |  |  |  |  |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

---

### 3.7 Penanganan Error dan Retry

**Masalah:** "coba ulang maksimal 2 kali" belum operasional.

**Perbaikan:** tentukan attempt, status code, backoff, dan timeout.

Kebijakan yang disarankan:

| Kondisi | Retry? | Tindakan |
|---|---|---|
| `408`, `429`, `500`, `502`, `503`, `504` | Ya | Backoff eksponensial + jitter |
| Timeout / connection error | Ya | Backoff eksponensial + jitter |
| `400`, `401`, `403`, `404`, `422` | Tidak | Fail fast, pesan error jelas |
| Response kosong | Ya, maksimal 1x | Catat sebagai content failure |
| `finish_reason=length` | Tidak di tengah run | Catat failure; jika perlu, ulangi eksperimen dengan `max_tokens` lebih besar |
| Semua attempt gagal | Tidak | Catat failure, lanjut ke run berikutnya |

Aturan:

1. Maksimal **3 attempt total** (1 initial + 2 retry).
2. Backoff: 2 detik, lalu 4 detik, ditambah jitter kecil.
3. Hormati header `Retry-After` jika tersedia.
4. Timeout 60 detik per attempt.
5. Jika memakai OpenAI SDK, set `max_retries=0`. Default SDK bisa
   melakukan retry sendiri sehingga total attempt menjadi berlipat.
6. Jangan retry error konfigurasi seperti API key salah atau model
   tidak ditemukan.
7. Catat jumlah attempt di log.

Pseudo-code:

```python
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3

for attempt in range(1, MAX_ATTEMPTS + 1):
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            timeout=config.timeout_s,
        )
        break
    except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
        if attempt == MAX_ATTEMPTS:
            raise
        delay = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
        time.sleep(delay)
```

Klarifikasi bagian "jawaban salah tidak divalidasi":

> Program tidak mem-parse jawaban untuk mengubah state dan tidak
> mengoreksi jawaban secara otomatis. Pemeriksaan kebenaran dilakukan
> manual memakai rubrik pada bagian 8. Response kosong atau terpotong
> tetap dideteksi sebagai kegagalan teknis, bukan sebagai validasi
> kebenaran jadwal.

---

### 3.8 Logging dan Reproducibility

**Masalah:** tanpa log mentah, tabel hasil tidak bisa diaudit dan
perbandingan antar run sulit dibuktikan.

**Perbaikan:** simpan satu baris JSON per run.

Contoh skema:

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

Ketentuan:

- Simpan di `llm/runs/YYYYMMDD-HHMMSS.jsonl`.
- Jangan simpan API key di log.
- Print ringkasan per run dengan `run_id` agar mudah dicocokkan.
- Hash prompt untuk memastikan prompt yang diulang benar-benar sama.
- Simpan raw response apa adanya; jangan diedit sebelum dinilai.

---

### 3.9 Testing

Test tidak boleh memanggil API asli.

Minimal:

- `build_prompt("basic", tasks, 180)` memuat semua task dan 180 menit.
- `build_prompt("structured", tasks, 180)` memuat aturan split, total,
  postpone, dan status.
- `build_prompt` untuk 7.2 memuat "60 minutes remain" dan "Do not
  schedule A again".
- `build_prompt` menolak varian yang tidak dikenal.
- `call_llm` retry pada `429` dan berhenti setelah 3 attempt.
- `call_llm` tidak retry pada `401`.
- `main` mencatat failure dan melanjutkan run berikutnya saat satu run
  gagal.
- Output `call_llm` mengisi metadata `model`, `finish_reason`, dan
  `latency_ms`.

Gunakan fake client atau `monkeypatch`; jangan memakai network di unit
test.

---

### 3.10 File dan Dependency

Struktur minimal:

```text
LLM-Only/
  llm/
    llm_app.py
    README.md
    .env.example
  tests/
    test_llm_app.py
  requirements.txt
  .gitignore
```

Rekomendasi:

- Python 3.10+ (samakan dengan Version A).
- `openai>=1.x` untuk client.
- `python-dotenv` opsional untuk memuat `.env`.
- `pytest` untuk test.
- `.gitignore`: `.env`, `llm/runs/`, `__pycache__/`, `.venv/`.
- `README.md`: cara setup, env vars, cara run, format output, dan
  catatan bahwa hasil OpenRouter dan Ollama tidak boleh dicampur.

---

## 4. Checklist Sebelum Run

- [ ] Model string sama persis dengan Version C, termasuk suffix.
- [ ] `temperature`, `top_p`, `max_tokens`, dan `seed` sama dengan C.
- [ ] System prompt sama dengan C, atau sama-sama tidak ada.
- [ ] Request B tidak mengirim `tools`/`tool_choice`.
- [ ] Prompt memakai `due_in_days` dan menit, bukan "tomorrow" dan jam.
- [ ] Prompt 1 dan Prompt 2 memakai blok task yang sama.
- [ ] Prompt 7.2 memuat sisa 60 menit, A sudah scheduled, dan D.
- [ ] 7.1 dijalankan 3x per prompt, interleaved.
- [ ] 7.2 dijalankan 3x per prompt.
- [ ] Retry maksimal 3 attempt, hanya untuk error sementara.
- [ ] `max_retries` SDK diset 0 jika retry manual.
- [ ] Timeout dan `max_tokens` diset eksplisit.
- [ ] Log JSONL menyimpan prompt, response, model, usage, dan latency.
- [ ] API key tidak masuk log.
- [ ] Rubrik memakai kriteria set Scheduled/Postponed.
- [ ] Hasil Ollama dipisahkan dari hasil OpenRouter.
- [ ] Test prompt builder dan retry berjalan tanpa network.

---

## 5. Yang Jangan Diubah

Agar Version B tetap menjadi baseline yang valid:

- Jangan menambahkan tools.
- Jangan menambahkan agent loop.
- Jangan menambahkan state atau memori percakapan.
- Jangan menambahkan validasi otomatis yang mengoreksi jadwal.
- Jangan menambahkan self-check instruction hanya di B.
- Jangan memakai JSON mode hanya di B.
- Jangan melakukan fallback otomatis dari OpenRouter ke Ollama di
  tengah eksperimen.
- Jangan mengubah prompt atau model di tengah eksperimen.
- Jangan mengedit jawaban mentah sebelum dinilai.

Yang diperbaiki adalah **cara menjalankan dan menilai eksperimen**,
bukan kemampuan Version B.

---

## 6. Contoh Hasil yang Diharapkan

### 7.1 Dasar

```text
A: 120 menit, Scheduled
B:  60 menit, Scheduled
C:  30 menit, Postponed
Total: 180 menit
```

### 7.2 Setelah D masuk

```text
A: 120 menit, Scheduled (sudah ada)
D:  60 menit, Scheduled
B:  60 menit, Postponed
C:  30 menit, Postponed
Total: 180 menit
```

Jika LLM menghasilkan urutan lain yang masih memenuhi set dan total,
catat sebagai variasi. Untuk Prompt 2, urutan A sebelum B (dan A
sebelum D) tetap dinilai sebagai kriteria kualitas.

---

## 7. Kesimpulan

Desain awal sudah layak sebagai dokumen konsep. Sebelum implementasi
dan perbandingan dengan Version C, minimal perbaiki:

1. fairness konfigurasi B vs C;
2. rubrik evaluasi berbasis set Scheduled/Postponed;
3. prompt kanonik dan prompt 7.2 yang eksplisit;
4. kebijakan retry yang operasional;
5. logging per run.

Sisanya bersifat peningkatan kualitas implementasi dan dokumentasi.
