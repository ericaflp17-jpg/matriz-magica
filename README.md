# Matriz Mágica

Aplicativo web móvel experimental para criar matrizes PES para Brother PE560L.

## Versão 0.8 (experimental)
- Segmentação de cada cor em objetos conectados.
- Preenchimento individual por objeto e contorno independente para recuperar a leitura das formas.
- Remoção de pequenos componentes isolados abaixo do limite mínimo.
- Comprimento máximo de ponto de preenchimento limitado a 2,5 mm.
- Espaçamento de preenchimento ajustável.
- Remoção de fundo somente quando conectado às bordas.
- Paleta sem dithering para reduzir ruído visual.
- Padrão inicial de 10 × 9,6 cm e 7 cores, alinhado ao teste de referência.

## Publicar no Render
1. Entre em https://render.com e abra o serviço conectado a este repositório.
2. Confirme Build command: `pip install -r requirements.txt`.
3. Confirme Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
4. Para testar esta versão, publique a branch `melhorias-bordado-v0-7` em um serviço de preview separado ou após revisão faça merge da PR.

## Limitações
Este protótipo ainda usa preenchimento raster. Não realiza digitalização profissional por objetos, pontos satin, underlay, compensação de puxamento ou otimização avançada de sequência. A prévia do software não garante resultado físico. Inspecione a matriz e faça teste em retalho antes de bordar uma peça final.
