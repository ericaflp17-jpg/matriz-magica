# Matriz Mágica 1.1

Cria matrizes PES (bastidor 10 x 10 cm, Brother PE560L) a partir de imagens.

- Preenchimento com underlay, compensação de repuxo e furos deslocados
- Ponto cetim nos traços; corrido triplo nos muito finos
- Arremates, cortes de linha e cores convertidas para a cartela Brother
- Proporção do desenho preservada; prévia dos pontos antes de baixar

## Render
Build: `pip install -r requirements.txt`
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`

Envie `app.py`, `engine.py`, `index.html` e `requirements.txt`.
Sempre teste em retalho com entretela.
