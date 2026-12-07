# PyInstaller spec — gera dist\MeetingAssistant\MeetingAssistant.exe (modo pasta)
import glob
import os
import site

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "sounddevice", "_sounddevice_data",
            "av", "tokenizers", "huggingface_hub"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:
        print(f"[spec] aviso: {pkg}: {e}")

# DLLs CUDA (pip: nvidia-cublas-cu12 / nvidia-cudnn-cu12) -> _internal/nvidia/<pkg>/bin
seen = set()
for sp in site.getsitepackages():
    for dll in glob.glob(os.path.join(sp, "nvidia", "*", "bin", "*.dll")):
        if dll in seen:
            continue
        seen.add(dll)
        binaries.append((dll, os.path.relpath(os.path.dirname(dll), sp)))
print(f"[spec] DLLs CUDA incluídas: {len(seen)}")
if not seen:
    print("[spec] ATENÇÃO: nenhuma DLL CUDA encontrada — o exe vai rodar só em CPU.")

a = Analysis(
    ["app.py"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["torch", "torchaudio", "matplotlib", "scipy", "pandas", "IPython", "jupyter"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MeetingAssistant",
          console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MeetingAssistant", upx=False)
