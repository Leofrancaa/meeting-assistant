# Meeting Assistant (local)

Transcrição local com faster-whisper (large-v3-turbo) e ata gerada por LLM local via Ollama (Qwen3-4B). Funciona com áudio misturando português, inglês e chinês. Depois dos downloads, roda 100% offline.

Testado para: Windows + NVIDIA com 4 GB de VRAM (RTX 500 Ada).

---

## Setup completo no notebook (copiar e colar)

Todos os comandos são para **PowerShell**.

### 1. Ollama + LLM (~2,5 GB)

```powershell
winget install --id Ollama.Ollama -e
# feche e abra o PowerShell de novo para o comando "ollama" aparecer no PATH

ollama pull hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M
ollama list
ollama run hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M "Responda só: ok"
```

Sem winget: instale pelo site https://ollama.com/download e rode os mesmos `ollama pull` / `ollama list`.

### 2. Código + build do .exe

Precisa de Python 3.11 ou 3.12 (64-bit) e Git.

```powershell
winget install --id Python.Python.3.12 -e
winget install --id Git.Git -e
# reabra o PowerShell

cd $HOME\Documents
git clone https://github.com/Leofrancaa/meeting-assistant.git
cd meeting-assistant
.\build.bat
```

Resultado: `dist\MeetingAssistant\MeetingAssistant.exe` (pasta de ~2 GB, já com as DLLs CUDA, não precisa instalar CUDA).

Para rodar sem gerar exe: `.\run.bat`.

### 3. Modelo Whisper (~1,6 GB) — opcional, para uso offline

Se o notebook tiver internet, **pule este passo**: o app baixa o Whisper sozinho na primeira execução.

Para deixar offline (ou se a rede bloquear o Hugging Face), baixe para `models\` na raiz do repo. Não precisa ativar a venv:

```powershell
cd $HOME\Documents\meeting-assistant
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as d; d('mobiuslabsgmbh/faster-whisper-large-v3-turbo', local_dir=r'models\faster-whisper-large-v3-turbo')"
```

A `.venv` é criada pelo `build.bat` (rode ele antes). O `build.bat` copia `models\` para `dist\MeetingAssistant\models\`. Se o exe já estiver gerado, copie na mão:

```powershell
Copy-Item models dist\MeetingAssistant\ -Recurse -Force
```

Não baixe direto em `dist\`: cada `build.bat` apaga essa pasta.

Alternativa com mais qualidade (mais lenta, ~3 GB, também cabe em 4 GB em int8): troque o repo por `Systran/faster-whisper-large-v3` e o destino por `models\faster-whisper-large-v3`, e no `config.json` (ao lado do exe) use `"whisper_model": "large-v3"`.

### 4. Checagem rápida

```powershell
nvidia-smi                 # driver NVIDIA ok (CUDA 12+)
ollama list                # modelo Qwen3 aparece
cd dist\MeetingAssistant
.\MeetingAssistant.exe
```

A barra de status do app deve mostrar `Ollama OK (...)`, e ao transcrever: `Transcrevendo (cuda)`. Se aparecer `(cpu)`, a GPU não foi usada; veja `meeting_assistant.log`.

### Resumo dos downloads

| O quê | Comando | Tamanho |
|---|---|---|
| LLM (ata) | `ollama pull hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` | ~2,5 GB |
| Whisper turbo | automático, ou `snapshot_download` do passo 3 | ~1,6 GB |
| Whisper large-v3 (opcional) | `snapshot_download` com `Systran/faster-whisper-large-v3` | ~3 GB |
| DLLs CUDA (cuBLAS/cuDNN) | instaladas pelo `build.bat` e empacotadas no exe | ~1,5 GB |

Rede corporativa bloqueando Hugging Face/Ollama? Faça os downloads em outra rede. Os modelos do Ollama ficam em `%USERPROFILE%\.ollama\models` e podem ser copiados entre máquinas.

## Interface web (recomendado)

```powershell
.\run_web.bat
```

Abre `http://127.0.0.1:8765` no navegador (só aceita conexões da própria máquina). Grava pelo microfone do PC, aceita áudio e `.txt` por arrastar e soltar, mostra a transcrição ao vivo com filtro por idioma, a ata estruturada (ações, decisões, tópicos), o histórico das reuniões e permite regerar a ata em outro idioma. Os arquivos continuam em `atas\`. Porta configurável em `config.json` (`"web_port"`).

A interface antiga (Tkinter) continua em `app.py` / `run.bat`.

---

## Uso

- **Abrir áudio…**: mp3/wav/m4a/mp4 → transcrição → ata.
- **● Gravar microfone**: transcrição ao vivo (atraso de até ~15 s); **■ Parar** gera a ata.
- **Ata de .txt…**: refaz a ata a partir de uma transcrição salva (ex.: em outro idioma).
- **Ata em**: idioma da ata (português / English / 中文).

Saída em `atas\` ao lado do exe: `*_transcricao.txt`, `*_ata.md`, `*_ata.json` e `*_gravacao.wav` (modo microfone).

## config.json (criado na 1ª execução, ao lado do exe)

| Chave | Padrão | Nota |
|---|---|---|
| `whisper_model` | `large-v3-turbo` | `large-v3`, `medium`, ou caminho de pasta |
| `device` | `auto` | `cuda` / `cpu` |
| `languages` | `["pt","en","zh"]` | idioma detectado por trecho, restrito a esta lista |
| `mic_max_chunk_s` | 15 | latência máxima do modo ao vivo |
| `llm_model` | Qwen3-4B Q4_K_M | qualquer modelo instalado no Ollama |
| `num_ctx` | 8192 | baixe para 6144 se o Ollama jogar camadas para a CPU |
| `chunk_tokens` | 2500 | tamanho de cada trecho no map-reduce da ata |

## Como funciona

1. Áudio → Silero VAD separa trechos de fala (pausa > 1,5 s ou até 25 s).
2. Cada trecho tem o idioma detectado (só entre pt/en/zh) e é transcrito pelo Whisper.
3. Whisper é descarregado da GPU.
4. LLM extrai tópicos/decisões/ações por bloco de transcrição e depois consolida numa ata única (map-reduce, para caber em 4 GB de VRAM).

## Limitações

- Sem diarização: o responsável só aparece quando o nome é dito ("o Wang fica com…").
- Troca de idioma no meio da mesma frase tende a sair num idioma só.
- Logs de erro: `meeting_assistant.log` ao lado do exe.

## Próximos passos

### Identificar quem fala (responsáveis sem nome citado)

Hoje a tarefa só ganha dono quando o nome é dito. A ideia é saber quem disse cada frase, para que "eu abro o chamado" vire "Leo — abrir chamado — hoje".

1. **Diarização** (ex.: pyannote): marcar cada trecho com `SPEAKER_00`, `SPEAKER_01`… e cruzar com as falas do Whisper. A transcrição passa a ter `[tempo] [idioma] [falante] fala`, e a LLM atribui o "eu" ao falante.
2. **Nomear falantes na interface**: ao fim da reunião, mostrar um trecho de cada `SPEAKER_XX` para o usuário escolher o nome; a ata é regerada com os nomes.
3. **Cadastro de voz**: cada participante frequente grava 15–20 s uma vez; o app compara a voz de cada falante com o cadastro e preenche o nome automaticamente. Quem não for reconhecido continua como "Falante N" e é nomeado no passo 2.
4. **Contexto como apoio**: a LLM usa pistas da conversa ("Leo, e o critério?" seguido da resposta) só para confirmar ou sugerir nomes.

Pontos de atenção:

- **VRAM (4 GB)**: rodar em sequência (Whisper → diarização → LLM), descarregando cada modelo antes do próximo; para reuniões curtas a diarização roda na CPU.
- **Sala com um microfone só**: falas sobrepostas e vozes parecidas reduzem a precisão; um microfone de mesa no centro ajuda.
- **Reuniões no Teams/Zoom**: a transcrição da plataforma já traz o nome de quem fala e pode ser importada no lugar da diarização.
