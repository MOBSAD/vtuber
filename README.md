# vtuber

Avatar 2D que copia seu rosto pela webcam: giro e inclinação da cabeça, piscadas,
boca aberta, sorriso e sobrancelhas. O personagem é desenhado por código (PySide6),
então não precisa de nenhum asset.

## Rodar

```bash
uv run vtuber.py                 # webcam 0, fundo verde
uv run vtuber.py --camera 1      # outra webcam
uv run vtuber.py --bg transparente
```

Requer Python 3.10–3.12 (limitação do MediaPipe); o `uv` baixa a versão certa sozinho.

## Atalhos

| Tecla       | Ação                                                   |
| ----------- | ------------------------------------------------------ |
| `C`         | Recalibrar (rosto neutro, olhando pra câmera)          |
| `B`         | Alternar fundo: verde → escuro → transparente          |
| `P`         | Mostrar/ocultar miniatura da webcam                    |
| `H`         | Ocultar/mostrar a ajuda na tela                        |
| `X`         | Inverter o espelhamento (avatar vira pro lado oposto)  |
| `D`         | Mostrar valores ao vivo (para ajustar a sensibilidade) |
| Scroll      | Zoom                                                   |
| `Esc` / `Q` | Sair                                                   |

Ao abrir, ele calibra sozinho em ~1 s: fique com o rosto neutro.

## Usar no OBS

1. Aperte `H` para esconder a ajuda (e `P` se a miniatura estiver visível).
2. No OBS: **Captura de janela** → escolha "VTuber".
3. Em Filtros → **Chroma Key** → verde. O fundo some e sobra só o avatar.

Com `--bg transparente` a janela fica sem borda, sempre no topo, e dá para arrastar
com o mouse (precisa de compositor; no Wayland/GNOME e KDE funciona).

## Ajustes

Sensibilidade, cores e cabelo ficam no topo de `vtuber.py` (`YAW_RANGE`, `SMILE_RANGE`,
`HAIR`, `SKIN`…). Para trocar o visual por um PNG ou Live2D, é só substituir os
métodos `draw_*` da classe `Avatar`; o rastreamento (`Tracker`/`extract`) não muda.
