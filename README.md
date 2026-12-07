# Meeting Assistant (local)

Transcrição local com faster-whisper (large-v3-turbo) e ata via Ollama (Qwen3-4B), tudo offline depois dos downloads.

## Pré-requisitos no notebook
1. Driver NVIDIA atualizado.
2. Ollama instalado e o modelo baixado:
   `ollama pull hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M`
3. (Opcional, uso offline do Whisper) copie o modelo para `models\` ao lado do exe:
   `hf download mobiuslabsgmbh/faster-whisper-large-v3-turbo --local-dir models\faster-whisper-large-v3-turbo`
   Sem isso, o app baixa o modelo (~800 MB) do Hugging Face na primeira execução.

## Gerar o .exe (em qualquer PC Windows com Python 3.11/3.12 64-bit)
Rode `build.bat`. O resultado fica em `dist\MeetingAssistant\` (~2 GB, por causa das DLLs CUDA).
Copie a **pasta inteira** para o notebook e abra `MeetingAssistant.exe`.

Para testar sem gerar exe: `run.bat`.

## Uso
- **Abrir áudio…**: mp3/wav/m4a/mp4 → transcrição → ata.
- **● Gravar microfone**: transcrição ao vivo; **■ Parar** gera a ata.
- **Ata de .txt…**: refaz a ata a partir de uma transcrição salva (ex.: em outro idioma).
- **Ata em**: idioma da ata (português / English / 中文).

Saída em `atas\`: `*_transcricao.txt`, `*_ata.md`, `*_ata.json`, e `*_gravacao.wav` no modo microfone.

## config.json (criado na 1ª execução, ao lado do exe)
| Chave | Padrão | Nota |
|---|---|---|
| `whisper_model` | `large-v3-turbo` | ou `large-v3` (melhor, mais lento), `medium`, ou caminho de pasta |
| `device` | `auto` | `cuda` / `cpu` |
| `languages` | `["pt","en","zh"]` | idioma detectado por trecho, restrito a esta lista |
| `mic_max_chunk_s` | 15 | latência máxima do ao vivo |
| `llm_model` | Qwen3-4B Q4_K_M | qualquer modelo do Ollama |
| `num_ctx` | 8192 | baixe para 6144 se o Ollama jogar camadas para a CPU |
| `chunk_tokens` | 2500 | tamanho de cada trecho no map-reduce |

## Limitações
- Sem diarização: o responsável só aparece quando o nome é dito ("o Wang fica com…").
- O idioma é detectado por trecho de fala (pausa > 1,5 s ou até 25 s). Troca de idioma no meio da mesma frase tende a sair num idioma só.
- Logs de erro: `meeting_assistant.log` ao lado do exe.
