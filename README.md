# Material aberto — inferência fuzzy para risco em taludes (IoT + CNN)

Material que acompanha a monografia *Inferência Fuzzy para tomada de decisão em
monitoramento do solo utilizando dados multimodais de IoT e Visão Computacional*
(Pedro Henrique Louback Campos, CEFET-MG, Divinópolis, 2026). Reúne o que é preciso
para reproduzir os números do texto: o motor fuzzy (configuração adotada, 18 regras),
os dados de entrada, os resultados, os *scripts* do Apêndice C e a interface.

Repositório: <https://github.com/PedroLouback/slope-risk-fuzzy-fusion>
Versão para a defesa: *tag* `v1.0-defesa`.

## O que é cada arquivo

| Caminho | O que é | Onde o texto usa |
|---|---|---|
| `exemplo.py` | Exemplo canônico: U = 0,72, I = 0 (NORMAL), D = 0,68 → R = 0,5772 (Alto) | Cap. 4 (exemplo de inferência) |
| `fuzzy_geotech/fuzzy_geotech.py` | Motor fuzzy Mamdani (scikit-fuzzy): funções de pertinência, **18 regras (uma por combinação das entradas)**, defuzzificação pelo centroide, classificação pelos cortes 0,225 / 0,525 / 0,775 | Cap. 3 |
| `fuzzy_geotech/sensor_data - Scen1.csv`, `Scen2`, `Scen3` | Os três cenários sintéticos de umidade e inclinação (288 linhas cada) | Cap. 3 (geração dos cenários) |
| `fuzzy_geotech/cnn_test_predictions.csv` | Saídas da CNN nas 85 imagens de teste (`p_intact`, `p_damage`) | Cap. 3 e 4 (evidência de dano D) |
| `fuzzy_geotech/run_comparison.py` | Roda as 8 configurações de funções de pertinência (T01 a T08) nos 3 cenários | Apêndice C |
| `fuzzy_geotech/results/` | Resultados das 24 simulações (8 configurações × 3 cenários), `comparison_summary.csv` e `IC95_T08.csv`. A configuração adotada está em `results/T08_tri_u_trap_d_risco/` | Cap. 4 e Apêndice C |
| `fuzzy_geotech/results/analises/` | Análises complementares em CSV: matriz de R para U e D de 0 a 1 com I = 0 e I = 1 (`matriz_R_UD.csv`, base da figura dos mapas de risco), Friedman e postos médios, defuzzificação, IC por imagem, métricas da CNN, cruzamentos das funções de pertinência do risco, linhas da Tabela 6, resumo do lote e resumo das 88 leituras reais (`trindade88_resumo.csv`) | Cap. 4 e Apêndice C |
| `scripts/bootstrap_ic.py` | Intervalos de confiança de 95 % (*bootstrap*) da configuração adotada | Apêndice C |
| `scripts/analises_complementares.py` | Gera os arquivos de `results/analises/` (Friedman e Nemenyi com SciPy, IC por imagem, defuzzificação, matriz de R, métricas da CNN) | Cap. 4 e Apêndice C |
| `scripts/verificar_defuzzificacao.py` | Confere centroide, *bisector* e média dos máximos nos 3 cenários | Apêndice C |
| `scripts/testes_motor.py` | Testes do motor: exemplo canônico, grade de U e D (nenhuma entrada sem regra), comportamento de R com I, U e D e extremos da umidade | Cap. 3 e 4 |
| `interface/` | Interface web (FastAPI + HTML/JS) que mostra o rastro das quatro etapas da inferência. Só a parte que roda no computador local | Cap. 4 |
| `dados_terceiros/` | Só o `LEIA-ME.md`: as leituras do protótipo de Trindade (2025) não estão incluídas; ver "Dados de terceiros" | Cap. 3 |
| `requirements.txt` | Versões das bibliotecas (as do Cap. 4) | Cap. 4 |
| `LICENSE` | Licença MIT para o código e os arquivos deste trabalho | — |

## Como rodar

Requer Python 3 (o texto registra 3.14; esta versão do material foi conferida em 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A conferência foi feita com scikit-fuzzy 0,5.0, pandas 3.0.5 e SciPy 1.18.1; NumPy 2.5.3 e
NetworkX 3.7 foram usados no lugar das versões fixadas em `requirements.txt`, e os
resultados saíram iguais.

1. **Exemplo canônico** (1 s):

   ```bash
   python3 exemplo.py
   ```

   Saída esperada: `R = 0,5772` e `Classe: Alto`.

2. **Testes do motor** (alguns minutos):

   ```bash
   python3 scripts/testes_motor.py
   ```

   Termina com `TODOS OS TESTES PASSARAM`. A grade de 101 × 101 pontos de U e D, com
   I = 0 e I = 1, não deixa nenhuma entrada sem regra. Quando U ou D aumentam, R pode
   recuar um pouco (até 0,004 em U e 0,011 em D), efeito do centroide; I alta nunca
   reduz R.

3. **Resultados das 8 configurações** (24 simulações; refaz `fuzzy_geotech/results/`):

   ```bash
   cd fuzzy_geotech
   python3 run_comparison.py
   cd ..
   ```

   Os valores de D vêm de `cnn_test_predictions.csv`, reamostrados de 85 para 288 por
   *bootstrap* com semente 42. Os cenários não têm semente (foram gerados no Minitab):
   a reprodução parte dos três CSV, não do Minitab. Os 24 arquivos de resultado saem
   idênticos aos incluídos aqui.

4. **Intervalos de confiança, Friedman e análises complementares** (depois do passo 3):

   ```bash
   python3 scripts/bootstrap_ic.py          # grava fuzzy_geotech/results/IC95_T08.csv
   python3 scripts/bootstrap_ic.py --check  # só confere com o arquivo gravado
   python3 scripts/analises_complementares.py  # grava em fuzzy_geotech/results/analises/ (cerca de 4 min)
   ```

   O Friedman (SciPy) dá χ² = 19,89 (ρ), 18,04 (H_norm) e 16,96 (amplitude), os valores do
   Apêndice C, com diferença crítica de Nemenyi de cerca de 6,06 para k = 8 e N = 3.
   A etapa das 88 leituras reais só roda se `dados_terceiros/leituras_trindade_88.csv`
   existir; sem ele, o *script* pula essa etapa e mantém o `trindade88_resumo.csv` incluído.

5. **Interface** (opcional):

   ```bash
   cd interface
   uvicorn api:app --port 8070
   ```

   Abrir <http://localhost:8070>. A interface usa o motor da pasta `fuzzy_geotech/` e
   não precisa de credenciais nem de acesso à nuvem. Ela escuta só em `127.0.0.1`
   (este computador).

## O que não está incluído

- **Imagens de taludes e modelo da CNN** (Araújo, Teixeira e Francês, 2024): ficam na fonte
  original, com o DOI na seção "Dados de terceiros". Aqui há só as saídas da CNN nas 85
  imagens de teste.
- **Leituras reais do protótipo de Trindade (2025)**: os dados originais são de Trindade (2025) e não estão
  incluídos. A pasta `dados_terceiros/` tem só o `LEIA-ME.md` (ver "Dados de terceiros"). O material traz apenas o
  resultado do motor nas 88 leituras reais, em forma agregada
  (`fuzzy_geotech/results/analises/trindade88_resumo.csv`), sem as leituras. Os três cenários sintéticos bastam
  para reproduzir os resultados do texto.
- **Arquivo mestre e projeto do Minitab** (`Dados Sensor (3 Cenários).csv`, `Minitab.mpx`):
  ficam com o autor. A reprodução parte dos três `sensor_data - Scen*.csv`.
- **Código do protótipo IoT-LoRa e a parte em nuvem** (coleta, armazenamento e serviços da
  AWS do protótipo de Trindade): não fazem parte deste trabalho. A interface daqui roda
  sozinha, no computador local, sem credenciais, sem rede externa e sem esses serviços.
- **Implantação da interface em contêiner ou em serviço de nuvem** (`Dockerfile` e arquivos
  de implantação) e as capturas de tela usadas na monografia.
- **Fontes LaTeX da monografia** e os arquivos de apoio à escrita.

## Como citar

> CAMPOS, Pedro Henrique Louback. **Inferência Fuzzy para tomada de decisão em
> monitoramento do solo utilizando dados multimodais de IoT e Visão Computacional.**
> 2026. Trabalho de Conclusão de Curso (Graduação em Engenharia de Computação) —
> Centro Federal de Educação Tecnológica de Minas Gerais, Campus Divinópolis, 2026.
> Material aberto: <https://github.com/PedroLouback/slope-risk-fuzzy-fusion>, versão `v1.0-defesa`.

## Dados de terceiros

**Leituras do protótipo IoT-LoRa (Trindade, 2025).** Os cenários sintéticos foram
gerados a partir de 88 leituras reais do protótipo de:

> TRINDADE, Diego Henrique Almeida. **Arquitetura IoT Baseada em LoRa para
> Monitoramento de Taludes: Um Protótipo de Sistema de Coleta de Dados.** 2025.
> Trabalho de Conclusão de Curso (Graduação em Engenharia de Computação) — Centro
> Federal de Educação Tecnológica de Minas Gerais, Divinópolis, 2025.

Em termo assinado em 17/10/2025, o autor do protótipo autorizou o uso dos dados por Pedro Henrique
Louback Campos, para fins acadêmicos, e declarou que os dados estão disponibilizados sob a licença
Creative Commons Atribuição 4.0 Internacional (CC BY 4.0,
<https://creativecommons.org/licenses/by/4.0/>). A licença exige atribuição: citar Trindade (2025), como
acima. O termo diz também que a autorização é restrita ao uso acadêmico. Por isso, as leituras originais
não foram publicadas aqui; só entram na pasta `dados_terceiros/` se o autor do protótipo confirmar que a
publicação está coberta pelo termo. O termo assinado fica com o autor da monografia e não faz parte
deste material.

O que este material traz dessas leituras é só o resultado agregado do motor
(`fuzzy_geotech/results/analises/trindade88_resumo.csv`).

Os arquivos `sensor_data - Scen*.csv` são sintéticos, gerados neste trabalho e
inspirados nessas leituras; não as contêm.

**Imagens de taludes e CNN (Araújo, Teixeira e Francês, 2024).** As imagens do conjunto de
dados e o modelo treinado **não** estão neste repositório. Ficam na fonte original:

> ARAÚJO, Thabatta M. A.; TEIXEIRA, Carlos A. M.; FRANCÊS, Carlos Renato Lisboa.
> Enhancing Geotechnical Damage Detection with Deep Learning: A Convolutional Neural
> Network Approach. **PeerJ Computer Science**, v. 10, e2052, 2024.
> DOI: <https://doi.org/10.7717/peerj-cs.2052>

Aqui estão só as saídas da CNN nas 85 imagens de teste (`cnn_test_predictions.csv`).
Essas saídas vêm de um teste feito pela orientadora durante o desenvolvimento do artigo;
elas não são a média das cinco execuções reportada no artigo (92,94 %).

## Licença

Código e arquivos deste trabalho: MIT (`LICENSE`). Dados e imagens de terceiros seguem
as licenças das fontes citadas acima.
