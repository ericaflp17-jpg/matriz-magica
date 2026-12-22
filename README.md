# Matriz Mágica

Aplicativo web móvel experimental para criar matrizes de bordado PES para Brother PE560L.

## Publicar no Render
1. Entre em https://render.com e conecte sua conta GitHub.
2. Escolha **New +** > **Web Service**.
3. Selecione o repositório `ericaflp17-jpg/matriz-magica`.
4. Configure:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Aguarde o deploy e abra o endereço HTTPS gerado no Chrome do Android.

## Como usar
Escolha uma ilustração, defina largura/altura até 10 cm, número de cores e espaçamento; toque em **Gerar arquivo PES**.

## Limitações importantes
Este protótipo gera pontos básicos por preenchimento raster e quantização de cores. Não faz digitalização profissional inteligente, reconhecimento de objetos, contornos satin, underlay, compensação de puxamento ou otimização avançada de sequência. O arquivo deve ser inspecionado em software de bordado e testado em retalho antes de qualquer uso final. Não é garantia de qualidade comercial ou compatibilidade de todo desenho com a máquina.
