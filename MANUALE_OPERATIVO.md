# VoxForge Studio — Manuale Operativo (macOS Apple Silicon)

## 1. Requisiti & Installazione macOS
- **Sistema**: macOS 13+ su Apple Silicon (M1/M2/M3/M4, arm64). Minimo 16 GB RAM unificata consigliati.
- **Spazio disco**: ~1.5 GB per l'app standalone + fino a 6 GB per i modelli AI (installabili su SSD esterno).
- **Installazione da DMG**:
  1. Apri `VoxForge Studio_<ver>_aarch64.dmg` e trascina `VoxForge Studio.app` in `/Applications`.
  2. Se macOS segnala app non firmata/danneggiata, esegui nel Terminale:
     `xattr -cr /Applications/VoxForge\ Studio.app`
  3. Avvia l'app: il backend Python standalone e FFmpeg si avviano automaticamente su `127.0.0.1:18421`.

## 2. Primo Avvio & Gestione Modelli AI
- Al primo avvio il pulsante **Modelli AI** mostra un indicatore ambra finché i pesi non sono presenti.
- **Cartella Modelli Custom / SSD Esterno**:
  1. Clicca **Modelli AI** → **Scegli cartella...** per selezionare una directory scrivibile (es. `/Volumes/SSD_Esterno/VoxForgeModels`).
  2. Verifica lo spazio libero mostrato nel pannello e clicca **Scarica** sul singolo pack o **Scarica Tutti**.
- **Modelli disponibili**:

| Pack | Funzione | Repository |
| :--- | :--- | :--- |
| `clearervoice` | Separazione parlanti + Silero VAD | `alibabasglab/MossFormer2_SS_16K` + `silero-vad` |
| `resemble_enhance` | Denoise UNet + Flow Matching 44.1 kHz | `ResembleAI/resemble-enhance` |
| `faster_whisper` | Trascrizione word-level + speaker align | `dropbox-dash/faster-whisper-large-v3-turbo` |

- Il cambio cartella è bloccato durante i download attivi. Usa **Annulla** per interrompere o **Elimina** per liberare spazio.

## 3. Workflow in 4 Fasi
1. **Importazione**: Trascina un file audio/video (`MP4`, `MKV`, `WAV`, `MP3`) nella finestra o usa **Importa Media**. FFmpeg estrae l'audio di lavoro in `~/Library/Application Support/VoxForgeStudio/jobs/`.
2. **Configurazione Pipeline (Barra Superiore + Inspector)**:
   - Attiva/disattiva i 3 stage: **Separa Voci**, **Studio Enhance**, **Trascrizione**.
   - **Parlanti**: `1`, `2` o `Auto` (MossFormer2 separa 2 tracce distinte se rilevati 2 parlanti).
   - **Denoise (`0–100%`)**: intensità rimozione rumore e riverbero (UNet).
   - **Qualità Studio (`0–100%`)**: mappa il numero di step Flow Matching (`NFE 32 → 64`).
   - **Naturalezza (`0.1–1.0`)**: controlla la temperatura di campionamento CFM.
   - **Dry/Wet (`0–100%`)**: miscela segnale originale pulito e segnale ricostruito.
   - Clicca **Avvia Pipeline** (Dynamic Model Swapping libera RAM/MPS tra uno stage e l'altro).
3. **Ascolto A/B & Editing Non Distruttivo**:
   - Commuta tra **Originale**, **Elaborata**, **Speaker 1** e **Speaker 2** sulle waveform sincronizzate.
   - Nell'editor trascrizione: **Clic** su una parola per posizionare la testina; **Backspace** o doppio clic / tasto taglio per escludere parole o pause (Edit Decision List non distruttiva con **Annulla Taglio**).
   - I tagli EDL vengono saltati in tempo reale durante la riproduzione.
4. **Esportazione**:
   - Seleziona la cartella di destinazione con **Cartella Output...**.
   - Formati: **Master WAV** (24-bit/48kHz), **Stems WAV** (tracce separate), **Video Remux** (applica audio master al video originale).
   - Opzioni: normalizzazione broadcast **-16 LUFS** e sottotitoli **SRT / VTT / TXT**.

## 4. Build & Release da Sorgente
- **Prerequisiti dev**: Xcode Command Line Tools, Python 3.11, Node.js 22+, Rust (`rustup`), Homebrew.
- **Setup ambiente locale**:
  ```bash
  ./scripts/setup_macos.sh
  ```
- **Build `.app` e `.dmg` standalone** (PyInstaller `--onedir` + static `ffmpeg`/`ffprobe` + `tauri build`):
  ```bash
  ./scripts/build_macos.sh
  ```
- **Pubblicazione GitHub Release** (crea/aggiorna tag e carica `.dmg` + `.sha256` via `gh`):
  ```bash
  ./scripts/release_github.sh v0.1.0
  ```

## 5. Risoluzione Problemi Rapida
- **Errore MPS su operatori non supportati**: `PYTORCH_ENABLE_MPS_FALLBACK=1` è attivo di default; se persiste riduci **Qualità Studio** (`NFE 32`).
- **Cartella modelli non scrivibile**: verifica i permessi macOS (*Impostazioni di Sistema → Privacy e Sicurezza → File e cartelle / Dischi rimovibili*) e premi **Scegli cartella...**.
- **Porta `18421` occupata**: chiudi eventuali istanze residue con `pkill -f voxforge-backend` oppure `lsof -ti:18421 | xargs kill -9`.
- **Log e dati persistenti**: `~/Library/Application Support/VoxForgeStudio/` (`settings.json`, `jobs/`, `cache/`).
