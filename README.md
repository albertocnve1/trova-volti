# Trova Volti

App per macOS (Apple Silicon) che trova una persona in un album di foto.
Lavora tutta in locale: nessuna foto e nessuna impronta esce dal computer, nessuna chiamata di rete.

## Scarica

### [⬇︎ Scarica Trova Volti per Mac](https://github.com/albertocnve1/trova-volti/releases/latest/download/Trova-Volti-macOS.zip)

Requisiti:
- Mac con chip Apple (M1 o successivi);
- macOS 14.4 o successivo.

### Come installarla

1. **Scarica l'app** con il link qui sopra.
   - Con Safari lo zip si apre da solo: nella cartella Download trovi **Trova Volti**.
   - Con altri browser, fai doppio clic sul file `Trova-Volti-macOS.zip` scaricato.
2. **Spostala in Applicazioni**: trascina **Trova Volti** nella cartella Applicazioni.
3. **Aprila la prima volta.** Al primo avvio macOS la blocca, perché non viene dall'App Store. Per sbloccarla:
   1. apri Trova Volti; compare un avviso, premi **Fine**;
   2. apri **Impostazioni di Sistema → Privacy e sicurezza**;
   3. scorri in fondo alla pagina e premi **Apri comunque** accanto a "Trova Volti";
   4. conferma con la password del Mac o con Touch ID, poi premi **Apri**.

   Va fatto una volta sola: dalle volte successive l'app si apre normalmente.

## Build (per chi sviluppa)

Serve Python 3.12 per arm64 (`brew install python@3.12`). Poi:

```bash
./build.sh
```

Lo script:
1. crea `.venv`;
2. installa le dipendenze con le versioni fissate in `requirements*.txt`;
3. controlla i modelli in `models/`;
4. esegue i test;
5. crea la `.app` con PyInstaller;
6. la prova senza interfaccia.

Alla fine stampa dove si trova l'app, cioè `dist/Trova Volti.app`.
Per metterla in Applicazioni:

```bash
ditto "dist/Trova Volti.app" "/Applications/Trova Volti.app"
```

Opzioni:
- `SKIP_TESTS=1 ./build.sh` salta i test;
- `PYTHON=/percorso/python3.12 ./build.sh` usa un Python specifico.

La rete serve solo durante la build, per scaricare le dipendenze. I modelli ONNX (`det_500m.onnx` e `w600k_mbf.onnx` di InsightFace *buffalo_s*) sono nel progetto e vengono inclusi nell'app.

## Uso

1. **Scegli cartella…** (⌘O), oppure trascina una cartella nella finestra. L'analisi parte subito e comprende le sottocartelle. I formati letti sono JPG, JPEG, PNG, WEBP e HEIC.
2. **Foto di riferimento…** (⌘R), oppure trascina una foto della persona nella finestra o nel riquadro a sinistra. Se la foto contiene più volti, fai clic su quello da cercare.
3. A destra compaiono le foto in cui c'è la persona, dalla più simile alla meno simile. Ogni foto mostra il riquadro sul volto trovato e il punteggio di somiglianza.
   - **Sensibilità**: spostando il cursore a destra si vedono più foto, a sinistra solo le più somiglianti. La soglia iniziale è 0,38.
   - **Doppio clic**: apre la foto in grande. Le frecce ← → passano alla foto precedente o successiva.
   - **Mostra nel Finder**: mostra nel Finder la foto selezionata.
   - **Esporta…**: copia le foto trovate in una cartella che scegli. Le foto originali non vengono mai modificate né spostate, e nella destinazione nessun file viene sovrascritto: se un nome è già usato, alla copia si aggiunge un numero, per esempio `foto (2).jpg`.

La prima analisi mostra le foto analizzate sul totale e il tempo stimato. Si può annullare: le foto già analizzate restano in cache. Le foto illeggibili vengono saltate e sono elencate nel link "foto non leggibili" a sinistra.

## Cache

Si trova in `~/Library/Application Support/Trova Volti/cache.sqlite3`.

- Per ogni foto contiene percorso, dimensione e data di modifica (la chiave della cache), i volti trovati con riquadro e impronta (512 numeri) e una miniatura.
- Una seconda ricerca nella stessa cartella, anche di un'altra persona, è quasi istantanea.
- Le foto nuove o modificate vengono rianalizzate, quelle cancellate vengono tolte dalla cache.
- **Per svuotarla** usa il pulsante **Svuota cache…** nella barra in alto, oppure *File → Svuota cache…*. In alternativa, ad app chiusa, cancella la cartella qui sopra.

L'eventuale registro degli errori si trova in `~/Library/Logs/Trova Volti/`.

## Note

- **Modelli e licenza**: SCRFD-500M per il rilevamento e ArcFace MobileFaceNet per le impronte, eseguiti con onnxruntime sulla CPU. In test di velocità CoreML non è risultato più veloce. I modelli InsightFace sono rilasciati **solo per uso non commerciale**.
- **Codice**: il motore (`src/trovavolti/core/`) non usa il pacchetto `insightface`, che va compilato, scarica i modelli da internet e appesantisce molto l'app. Riproduce però la stessa elaborazione: un test confronta i risultati con quelli del pacchetto ufficiale.
- **Test**: con `.venv/bin/python -m pytest`. Le foto di prova sono di pubblico dominio (vedi `tests/fixtures/CREDITS.md`).
- **Verifica senza interfaccia**:

  ```bash
  "dist/Trova Volti.app/Contents/MacOS/TrovaVolti" --self-test <cartella> <foto_riferimento>
  ```

  Usa una cache temporanea.
