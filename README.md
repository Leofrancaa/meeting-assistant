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

Precisa de Python entre 3.11 e 3.14 (64-bit) e Git. O 3.15 ainda não serve: o `onnxruntime` não tem versão para ele. Pode ter os dois instalados; o `run_web.bat` escolhe o certo sozinho.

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

Abre `http://127.0.0.1:8765` no navegador (só aceita conexões da própria máquina). Grava pelo microfone do PC, aceita áudio e `.txt` por arrastar e soltar, mostra a transcrição ao vivo com filtro por idioma, a ata estruturada (ações, decisões, tópicos), o histórico das reuniões (com a lixeira para apagar) e mostra a mesma ata em português, inglês e chinês. Enquanto algo roda, o PC não suspende; quando a ata fica pronta com a tela em outra janela, o navegador avisa (aceite a notificação na primeira vez). Os arquivos continuam em `atas\`. Porta configurável em `config.json` (`"web_port"`).

### A ata nos três idiomas

A ata sai no idioma escolhido em **Ata em** e em seguida é traduzida para os outros dois, frase por frase. Não é uma ata nova: os itens são os mesmos. Números, dias da semana, nomes e siglas são conferidos; a frase que o modelo não conseguir traduzir sem trocar um deles fica no idioma original, com um aviso. A bolinha verde no idioma mostra que aquela versão existe.

- **Editar** a versão principal atualiza as outras, só nas frases que mudaram. Editar uma tradução muda só ela, e ela passa a não ser mais atualizada sozinha (aparece o botão **Atualizar**).
- PDF, Copiar, Baixar e Editar valem para a versão que está na tela. Os arquivos das traduções são `*_ata.pt.*`, `*_ata.en.*` e `*_ata.zh.*`.
- Para gravar outra reunião não precisa esperar a tradução: ela para na hora e dá para fazer depois, pela própria ata.

### Ouvir e refazer

- Clique no **horário** de uma fala para ouvir a gravação dali. Espaço pausa, Esc fecha.
- **Refazer** transcreve de novo o áudio guardado, com o glossário e a versão atual do app. Use depois de acrescentar siglas, depois de atualizar o app ou se ele fechou no meio da gravação. Os nomes das pessoas são mantidos; as correções no texto e a ata são substituídas. Até a transcrição nova ficar pronta, nada é mexido.

O áudio de toda reunião, gravado ou enviado, fica em `atas\*_gravacao.wav` (cerca de 115 MB por hora). Apagar a reunião no histórico apaga o áudio.

### Se o microfone cair

Fone desligado, sem bateria ou desconectado: aparece uma faixa vermelha, a gravação segue (com silêncio no lugar do microfone; o som do PC continua) e o app tenta religar a cada 2 s. Se o microfone escolhido sumir, passa a gravar pelo padrão do Windows e diz qual é.

### Reunião online (Teams, WeChat, Tencent Meeting…)

Em **Gravar ao vivo**, escolha **Online**: o app grava o seu microfone e o som que sai do computador ao mesmo tempo. Não entra nenhum robô na chamada e funciona com qualquer programa.

- **Som do computador** em *Automático* grava todos os alto-falantes e fones ativos. Se trocar de fone no meio da reunião, ele acompanha.
- As barras **Microfone** e **Som do PC** mostram se os dois estão chegando. Se o PC ficar mudo por 45 s, aparece um aviso.
- **Use fone.** Sem fone, o microfone pega de novo a voz dos outros; o app reconhece esse eco e abafa, mas quem falar por cima perde qualidade.
- **Todo mundo na mesma sala? Use "Na sala"**, gravando em um PC só. Em **Online**, com colegas perto, o seu microfone ouve a pessoa ao vivo e a chamada repete a mesma fala ~1 s depois. Ao parar, o app mede esse atraso e fica com uma voz só, mas o texto ao vivo ainda sai repetido e a gravação "Na sala" continua melhor.
- O mudo da chamada não vale para o app: com ele ligado, o seu microfone continua sendo gravado aqui. Para gravar só os outros, escolha **Sem microfone**.
- Avise os participantes que a reunião está sendo gravada.

Só Windows. Quem falou é separado pela voz, e quem está no seu microfone nunca é confundido com quem está na chamada.

O microfone e o som do PC ficam guardados separados em `atas\*_faixas.wav` (cerca de 230 MB por hora), para dar para refazer a limpeza. Apagar a reunião no histórico apaga esse arquivo também.

### Corrigir a transcrição e a ata

- **Fala errada**: passe o mouse na fala, clique no lápis, corrija e aperte Enter. "Apagar fala" remove. A ata não muda sozinha: edite nela também ou clique em Regerar.
- **Ata**: botão **Editar**. Dá para mudar título, data da reunião, resumo, ações, decisões, tópicos, próximos passos e pendências, e acrescentar ou remover itens. Ao salvar, o PDF, o Markdown e o JSON são refeitos. Regerar apaga o que foi editado à mão (o app pergunta antes).

### Prazos com data

"Até sexta" vira `Até sexta (18/12/2026)`, contando a partir do dia da reunião: o começo da gravação ou, em áudio enviado, a data do arquivo. Se a data estiver errada, mude em **Editar** e os prazos são recalculados. Prazo sem dia certo ("semana que vem", "fim da semana", "em 3 dias úteis", "sexta que vem" dito na quarta) fica só com o texto.

### Quem falou

Ao fim da transcrição, o app separa as vozes e cada fala sai como `[tempo] [idioma] [pessoa] fala`. Quando alguém diz "deixa comigo", a tarefa vai para quem falou, mesmo sem nome citado.

- **Vozes cadastradas** (tela inicial): grave 15 s de cada pessoa da equipe e ela passa a ser reconhecida sozinha.
- **Quem não for reconhecido** aparece como "Falante N". O app para antes da ata: ouça o trecho, escreva o nome e clique em **Salvar e gerar ata**. Com "Lembrar estas vozes" marcado, a pessoa é reconhecida da próxima vez. Se todo mundo for reconhecido, a ata sai direto.
- **Fala com a pessoa errada**: clique no nome dela na transcrição e escolha quem falou.
- **Participantes**: se souber quantas pessoas vão falar, informe; a separação fica mais confiável. O mesmo nome em dois falantes junta os dois.

Roda na CPU (não usa a VRAM) e não precisa de token. Na primeira vez baixa ~33 MB do GitHub para `models\diarizacao\`. Sem internet, copie essa pasta de outra máquina.

As vozes ficam em `vozes.json`, só nesta máquina, como assinatura numérica (não é áudio). Ainda assim é dado biométrico: cadastre com a concordância da pessoa. As assinaturas de cada reunião ficam em `atas\*_falantes.json`.

### Idiomas e frases inventadas

Antes de transcrever, o app ouve a gravação inteira para saber quais idiomas foram falados de verdade; um idioma que ninguém falou não entra mais no texto por causa de uma respiração ou de um clique. Pedaço que o Whisper não entendeu é descartado em vez de virar frase, e "Obrigado" ou "Thank you" solto só fica se houver fala clara ali. O que foi descartado aparece no `meeting_assistant.log`.

Se as suas reuniões são sempre num idioma só, deixe só ele em `"languages"` no `config.json` (ex.: `["pt"]`).

### Reunião longa

Com mais de uns 10 minutos de conversa, a ata é feita de outro jeito: o modelo lê fala por fala e separa quem promete, pede ou combina algo de quem só explica ou opina. Ações e decisões saem só das primeiras, então "o teste precisa de uma câmara de 1,5 m" não vira tarefa. Os tópicos são limitados (3 por trecho de ~10 min). Uma hora de reunião leva uns 5 minutos em placa de 4 GB.

### Transcrição de outro programa

Arraste o `.txt`, `.vtt` ou `.srt` exportado do Teams, Zoom, Meet, tl;dv etc. O app reconhece quem falou e o horário (`0:19 - Nome` com a fala embaixo, `Nome  0:19`, `[0:19] Nome: fala`, `Nome: fala`) e faz a ata como se a reunião tivesse sido gravada aqui. Nome que o outro programa ouviu errado se resolve no glossário (ex.: `BYD = Biodia, BioAg, BOEG`) e em **Regerar**.

### Siglas e termos

Em **Siglas e termos** (arquivo `glossario.txt`), um por linha:

```
BYD
MES (sistema de execução da manufatura)
Mech-Mind = mequimaind, mec mind
```

Os termos viram dica para o Whisper, `B.Y.D.`/`B Y D`/`byd` viram `BYD`, o que vem depois do `=` é corrigido e o significado entre parênteses ajuda a LLM. Os nomes das vozes cadastradas entram na dica sozinhos. Cabem uns 240 caracteres na dica (~40 siglas); deixe os mais importantes no topo. A correção vale para a lista toda.

Termos em **chinês** vão na mesma lista e só são usados em falas em chinês (os 12 primeiros). Depois da transcrição, a LLM ainda corrige nessas falas palavras trocadas por outras de som parecido (超市 → 超时); só são aceitas trocas pontuais, com números e siglas iguais. O que mudou fica no `meeting_assistant.log`.

No microfone, o texto ao vivo é uma prévia. Ao parar, a gravação inteira é transcrita de novo, com trechos mais longos e sem cortes no meio da fala.

### PDF

Botão **PDF** na ata. Também fica salvo em `atas\*_ata.pdf`. **Copiar** leva a ata com títulos e tabela para o Outlook e o Teams, e como texto limpo para o WeChat.

A interface antiga (Tkinter) continua em `app.py` / `run.bat`.

---

## Uso

- **Abrir áudio…**: mp3/wav/m4a/mp4 → transcrição → ata.
- **● Gravar microfone**: transcrição ao vivo (atraso de até ~15 s); **■ Parar** gera a ata.
- **Ata de .txt…**: refaz a ata a partir de uma transcrição salva (ex.: em outro idioma).
- **Ata em**: idioma da ata (português / English / 中文).

Saída em `atas\` ao lado do exe: `*_transcricao.txt`, `*_ata.md`, `*_ata.json`, `*_gravacao.wav`, `*_faixas.wav` (reunião online) e, na interface web, `*_ata.pdf` e `*_falantes.json`.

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
| `final_pass` | `true` | microfone: retranscreve a gravação inteira ao parar |
| `llm_full_gpu` | `true` | põe o modelo da ata inteiro na placa de vídeo. Sozinho, o Ollama deixa parte no processador em placa de 4 GB. Se não couber, volta ao automático |
| `ata_versions` | `["português", "English", "中文"]` | idiomas em que a ata é guardada. `[]` desliga a tradução automática |
| `use_context` | `true` | passa a fala anterior ao Whisper como contexto |
| `diarization` | `true` | identifica quem fala (interface web) |
| `diar_similarity` | 0.38 | aparecem falantes demais: diminua; juntou pessoas diferentes: aumente |
| `review_speakers` | `true` | com alguém sem nome, espera você conferir antes de gerar a ata |
| `fix_zh` | `true` | a LLM corrige palavras de som parecido nas falas em chinês |
| `voice_threshold` | 0.6 | reconheceu a pessoa errada: aumente; não reconhece ninguém: diminua |

## Como funciona

1. Áudio → Silero VAD separa trechos de fala (pausa > 1,5 s ou até 25 s).
2. Cada trecho tem o idioma detectado (só entre pt/en/zh) e é transcrito pelo Whisper. Depois de saber quem falou, o idioma das falas curtas é conferido de novo, para o Whisper não traduzir em vez de transcrever.
3. Em paralelo, na CPU, `diarize.py` separa as vozes (pyannote segmentation 3.0 + WeSpeaker via sherpa-onnx) e compara com as cadastradas.
4. Whisper é descarregado da GPU.
5. Ata em etapas (`minutes.py`), por trecho de até `chunk_tokens`:
   - **listas**: ações, decisões, pendências e próximos passos, cada item com a linha de origem;
   - **conferência**: falas como "eu mando…", "I'll…", "我…", "ainda não…" que não viraram item são perguntadas de novo, uma a uma;
   - **tópicos**: cada frase diz de que linhas da transcrição saiu;
   - **checagem**: cada frase é conferida com a transcrição. O que ninguém disse sai; o que foi dito em parte é reescrito só com as linhas de origem. Sigla, número ou item das listas que ficou de fora entra. Fala que nenhuma frase conta é classificada: objetivo da reunião e assunto de trabalho entram, cumprimento e conversa pessoal não;
   - **resumo**: as frases mais importantes dos tópicos já conferidos.

   Números, dias da semana, períodos, siglas, dono da tarefa e repetição são decididos por código, não pela LLM. O que foi tirado ou reescrito fica no `meeting_assistant.log`. Se uma etapa falhar, usa o modo simples, de uma chamada só.
6. `translate.py` faz as versões nos outros idiomas a partir da ata pronta.
7. `dates.py` põe a data nos prazos falados, também por regra.

Na reunião online, `sysaudio.py` lê o som do PC (WASAPI loopback) e mistura com o microfone só para o texto ao vivo. Ao parar, `tracks.py` volta às duas faixas separadas: mede o atraso entre elas, alinha e, a cada instante, deixa só aquela em que a voz está mais direta. Fala que o Whisper entendeu mal é tentada de novo pela outra faixa. Os falantes do microfone e os da chamada são agrupados em separado.

## Limitações

- Pessoas falando ao mesmo tempo, vozes muito parecidas ou microfone longe reduzem o acerto de quem falou. Um microfone de mesa no centro ajuda.
- A identificação de quem fala só existe na interface web; `app.py`/exe usa só o glossário.
- Troca de idioma no meio da mesma frase tende a sair num idioma só.
- Logs de erro: `meeting_assistant.log` ao lado do exe.

## Próximos passos

- Usar pistas da conversa ("Leo, e o critério?" seguido da resposta) para sugerir nomes de quem ainda não tem voz cadastrada.
- Importar transcrições do Teams/Zoom, que já trazem o nome de quem fala.
