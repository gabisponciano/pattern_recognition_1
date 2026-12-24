# Trabalho Computacional 1 — Reconhecimento de Padrões

Classificação da ação de um robô móvel na tarefa de navegação por seguimento de paredes.

## Base de dados

[Wall-Following Robot Navigation Data](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) (UCI).

Os dados foram coletados com o robô SCITOS G5 percorrendo uma sala no sentido horário, seguindo a parede, a 9 amostras por segundo. O robô tem 24 sensores de ultrassom ao redor do corpo. Este trabalho usa a versão com **4 atributos** (`sensor_readings_4.data`): cada atributo é a menor leitura entre os sensores de um arco de 60°.

| Atributo | Descrição |
|---|---|
| `SD_front` | menor distância na frente do robô |
| `SD_left` | menor distância à esquerda |
| `SD_right` | menor distância à direita |
| `SD_back` | menor distância atrás |

As distâncias estão em metros, e 5,0 m é o alcance máximo do sensor.

**Classes** (ação do robô), com 5456 instâncias no total:

| Classe | Instâncias | % |
|---|---|---|
| Move-Forward | 2205 | 40,4 |
| Sharp-Right-Turn | 2097 | 38,4 |
| Slight-Right-Turn | 826 | 15,1 |
| Slight-Left-Turn | 328 | 6,0 |

Segundo os autores, o problema não é linearmente separável.

## Pré-processamento

Feito em `data_process.ipynb`, que gera `sensor_readings_4_processed.csv`. O resultado tem 5406 instâncias.

- A base não tem valores ausentes.
- As 50 linhas duplicadas foram removidas.
- Os atributos foram normalizados com z-score (média 0, desvio-padrão 1).
- Outliers e leituras saturadas em 5,0 m foram mantidos, porque são medições reais.

## Organização do código

```
Questão 1.ipynb                  Questão 1: análise estatística descritiva da base
data_process.ipynb               pré-processamento (gera a base processada)
avaliacao.py                     protocolo de avaliação comum a todos os classificadores
questao_2/
    base_nao_processada/         Questão 2 com a base original (sem pré-processamento)
        OBS1.ipynb, OBS2_3.ipynb, OBS4.ipynb
    base_processada/             Questão 2 com a base processada (sem duplicatas, z-score)
        OBS1.ipynb, OBS2_3.ipynb, OBS4.ipynb
comparacao.ipynb                 comparação entre todos os classificadores e as duas bases
resultados/                      resultados gerados pelos notebooks (CSV, LaTeX e imagens)
wall+following+robot+navigation+data/   arquivos da base
```

### Questão 1

`Questão 1.ipynb` responde aos itens (i) a (v) do enunciado: classes e instâncias por classe, média, variância, assimetria e curtose por classe, histogramas, scatterplot map e matriz de correlação.

### Questão 2

Os classificadores são implementados com scikit-learn:
- 1-NN com distância de Minkowski (m ∈ {1/2, 2/3, 1, 3/2, 2, 5/2})
- distância mínima ao centroide (média e distância euclidiana)
- distância mínima ao centroide, versão robusta a outliers (mediana e distância de Manhattan)
- máxima correlação (cosseno entre a amostra e o centroide da classe)

Cada base tem uma pasta em `questao_2/` (`base_nao_processada/` e `base_processada/`) com um notebook por observação do enunciado; as OBS 2 e 3 ficam juntas. Cada notebook roda os quatro classificadores e apresenta só o que aquela observação pede:

| Notebook | Conteúdo |
|---|---|
| `OBS1.ipynb` | tempos de treinamento e de teste |
| `OBS2_3.ipynb` | estatísticas da acurácia em 100 rodadas para cada divisão treino/teste (20/80, 30/70, 50/50, 70/30 e 80/20), com gráfico, e matrizes de confusão da melhor e da pior rodada |
| `OBS4.ipynb` | desempenho por classe |

O protocolo fica em `avaliacao.py` e é o mesmo para todos os classificadores. Cada classificador é avaliado em 100 rodadas independentes e estratificadas para cada divisão treino/teste. Numa mesma rodada, todos os modelos usam a mesma divisão. A semente é fixa, então as acurácias são iguais em todos os notebooks; só os tempos medidos variam entre execuções.

As tabelas são gravadas em LaTeX em `resultados/latex/` e como imagem em `resultados/tabelas/`. O `OBS1.ipynb` também grava os resultados de cada rodada em CSV, que o `comparacao.ipynb` usa. Cada base grava os seus resultados em `base_nao_processada/` ou `base_processada/` dentro dessas pastas.

## Como executar

Requer Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Ordem de execução:
1. `data_process.ipynb`, que gera a base processada. Só é necessário para os notebooks que usam essa base.
2. `Questão 1.ipynb`.
3. Os notebooks `questao_2/<base>/OBS*.ipynb` de cada base. Cada um leva cerca de 4 minutos, quase todos no 1-NN.
4. `comparacao.ipynb`, depois dos `OBS1.ipynb`.

## Uso de inteligência artificial

As análises e interpretações dos resultados, presentes nos notebooks, foram feitas por mim. A inteligência artificial foi usada na estruturação do texto, além de auxiliar no código e neste README, usando o Claude Code (Anthropic).
