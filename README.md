# Material aberto — inferência fuzzy para risco em taludes (IoT + CNN)

Material que acompanha a monografia *Inferência Fuzzy para tomada de decisão em
monitoramento do solo utilizando dados multimodais de IoT e Visão Computacional*
(Pedro Henrique Louback Campos, CEFET-MG, Divinópolis, 2026). Reúne o que é preciso
para reproduzir os números do texto: o motor fuzzy (configuração adotada, 14 regras),
os dados de entrada, os resultados, os *scripts* do Apêndice C e a interface.

Versão para a defesa: *tag* `v1.0-defesa`.

## O que é cada arquivo

| Caminho | O que é | Onde o texto usa |
|---|---|---|
| `exemplo.py` | Exemplo canônico: U = 0,72, I = 0 (NORMAL), D = 0,68 → R = 0,5772 (Alto) | Cap. 4 (exemplo de inferência) |
| `fuzzy_geotech/fuzzy_geotech.py` | Motor fuzzy Mamdani (scikit-fuzzy): funções de pertinência, 14 regras, defuzzificação pelo centroide, classificação pelos cortes 0,225 / 0,525 / 0,775 | Cap. 3 |
| `fuzzy_geotech/sensor_data - Scen1.csv`, `Scen2`, `Scen3` | Os três cenários sintéticos de umidade e inclinação (288 linhas cada) | Cap. 3 (geração dos cenários) |
| `fuzzy_geotech/cnn_test_predictions.csv` | Saídas da CNN nas 85 imagens de teste (`p_intact`, `p_damage`) | Cap. 3 e 4 (evidência de dano D) |
| `fuzzy_geotech/run_comparison.py` | Roda as 8 configurações de funções de pertinência (T01 a T08) nos 3 cenários | Apêndice C |
| `fuzzy_geotech/results/` | Resultados das 24 simulações (8 configurações × 3 cenários), `comparison_summary.csv` e `IC95_T08.csv`. A configuração adotada está em `results/T08_tri_u_trap_d_risco/` | Cap. 4 e Apêndice C |
| `scripts/bootstrap_ic.py` | Intervalos de confiança de 95 % (*bootstrap*) da configuração adotada | Apêndice C |
| `scripts/friedman_nemenyi.py` | Teste de Friedman e pós-hoc de Nemenyi entre as 8 configurações | Apêndice C |
| `interface/` | Interface web (FastAPI + HTML/JS) que mostra o rastro das quatro etapas da inferência. Só a parte que roda no computador local | Cap. 4 |
| `dados_terceiros/` | Reservada às leituras do protótipo de Trindade (2025); ver "Dados de terceiros" | Cap. 3 |
| `requirements.txt` | Versões das bibliotecas (as do Cap. 4) | Cap. 4 |
| `LICENSE` | Licença MIT para o código e os arquivos deste trabalho | — |

## Como rodar

Requer Python 3 (o texto registra 3.14; a conferência foi feita em 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. **Exemplo canônico** (1 s):

   ```bash
   python3 exemplo.py
   ```

   Saída esperada: `R = 0,5772` e `Classe: Alto`.

2. **Resultados das 8 configurações** (24 simulações; refaz `fuzzy_geotech/results/`):

   ```bash
   cd fuzzy_geotech
   python3 run_comparison.py
   cd ..
   ```

   Os valores de D vêm de `cnn_test_predictions.csv`, reamostrados de 85 para 288 por
   *bootstrap* com semente 42. Os cenários não têm semente (foram gerados no Minitab):
   a reprodução parte dos três CSV, não do Minitab.

3. **Intervalos de confiança e teste de Friedman** (depois do passo 2):

   ```bash
   python3 scripts/bootstrap_ic.py          # grava fuzzy_geotech/results/IC95_T08.csv
   python3 scripts/bootstrap_ic.py --check  # só confere com o arquivo gravado
   python3 scripts/friedman_nemenyi.py      # grava em fuzzy_geotech/results/friedman/
   ```

   O Friedman dá χ² = 19,22 (ρ), 14,47 (H_norm) e 10,90 (amplitude), os valores do
   Apêndice C. O pós-hoc de Nemenyi usa `scikit-posthocs` se estiver instalado
   (`pip install scikit-posthocs`); sem ele, o *script* usa a implementação própria.

4. **Interface** (opcional):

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
- **Leituras reais do protótipo de Trindade (2025)**: a pasta `dados_terceiros/` está vazia
  até a licença ser confirmada (ver "Dados de terceiros"). Os três cenários sintéticos bastam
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
> Material aberto: [URL do repositório aberto], versão `v1.0-defesa`.

## Dados de terceiros

**Leituras do protótipo IoT-LoRa (Trindade, 2025).** Os cenários sintéticos foram
gerados a partir de 88 leituras reais do protótipo de:

> TRINDADE, Diego Henrique Almeida. **Arquitetura IoT Baseada em LoRa para
> Monitoramento de Taludes: Um Protótipo de Sistema de Coleta de Dados.** 2025.
> Trabalho de Conclusão de Curso (Graduação em Engenharia de Computação) — Centro
> Federal de Educação Tecnológica de Minas Gerais, Divinópolis, 2025.

O autor do protótipo autorizou o uso e a publicação das leituras sob uma licença
Creative Commons: **[tipo e versão da licença — preencher a partir do documento de
Trindade]**. As leituras só são publicadas na pasta `dados_terceiros/` com estas
condições:

- **BY**: citar Trindade (2025), como acima, junto dos arquivos e no uso que se fizer deles;
- **SA**: publicar as leituras sob a mesma licença;
- **NC**: não usar as leituras para fins comerciais;
- **ND**: publicar os arquivos como foram recebidos, sem remover colunas nem renomear;
  qualquer transformação fica em arquivo separado.

Os arquivos `sensor_data - Scen*.csv` são sintéticos, gerados neste trabalho e
inspirados nessas leituras; não as contêm.

**Imagens de taludes e CNN (Araújo, Teixeira e Francês, 2024).** As imagens do conjunto de
dados e o modelo treinado **não** estão neste repositório. Ficam na fonte original:

> ARAÚJO, Thabatta M. A.; TEIXEIRA, Carlos A. M.; FRANCÊS, Carlos Renato Lisboa.
> Enhancing Geotechnical Damage Detection with Deep Learning: A Convolutional Neural
> Network Approach. **PeerJ Computer Science**, v. 10, e2052, 2024.
> DOI: <https://doi.org/10.7717/peerj-cs.2052>

Aqui estão só as saídas da CNN nas 85 imagens de teste (`cnn_test_predictions.csv`),
que são resultado do modelo deles aplicado às imagens deles.

## Licença

Código e arquivos deste trabalho: MIT (`LICENSE`). Dados e imagens de terceiros seguem
as licenças das fontes citadas acima.
