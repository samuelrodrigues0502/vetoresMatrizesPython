# Interpolação polinomial — estudo comparativo: implementação manual vs NumPy vs SciPy

Objetivo
--------
Estudar o uso de matrizes em Python para resolver sistemas lineares aplicados à
interpolação polinomial. Comparar uma implementação didática de eliminação de
Gauss com as rotinas otimizadas de NumPy e SciPy, avaliando corretude, tempo e
estabilidade numérica.

Como executar
-------------
# Interpolação polinomial — estudo comparativo (manual vs NumPy vs SciPy)

Este repositório contém uma implementação didática de interpolação polinomial
obtida resolvendo sistemas lineares Vandermonde. O objetivo é comparar:

- uma implementação manual (eliminação de Gauss com pivoteamento parcial),
- as rotinas otimizadas de NumPy (`np.linalg.solve`) e
- a implementação de SciPy (`scipy.linalg.solve`, quando disponível).

O código foca em didática: clareza das operações matriciais, medições de
tempo (com warm-up) e análise simples de estabilidade numérica (número de
condição da matriz Vandermonde, comparação de coeficientes e erro de
interpolação nos pontos).

Arquivos importantes
--------------------
- `main.py` — implementação consolidada das funções (Vandermonde, solver
  manual, wrappers para NumPy/SciPy, avaliação do polinômio), demos e testes
  integrados. Rode com `--test` para executar os testes unitários.
- `requirements.txt` — dependências principais (numpy, scipy). Use um venv
  e instale essas dependências para obter os testes/demos completos.

Instalação rápida (Windows PowerShell)
-------------------------------------
1. Criar um ambiente virtual (recomendado):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # ou ative de acordo com sua política
```

2. Atualizar pip e instalar dependências:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Como executar
--------------
- Rodar o demo principal (imprime comparação de métodos e caso mal
  condicionado):

```powershell
.\.venv\Scripts\python.exe .\main.py
```

- Rodar os testes unitários (integrados em `main.py`):

```powershell
.\.venv\Scripts\python.exe .\main.py --test
```

O que observar
--------------
- Para poucos pontos e nós bem distribuídos, os coeficientes obtidos pelos
  três métodos são numericamente equivalentes (diferenças ~1e-15) e o erro de
  interpolação nos pontos é ~0.
- Para muitos pontos equiespaçados, a matriz de Vandermonde se torna mal
  condicionada — o número de condição cresce rapidamente. Isso pode causar
  grandes diferenças entre coeficientes calculados por métodos diferentes,
  mesmo quando o polinômio ainda passa aproximadamente pelos pontos.
- O `main.py` inclui um warm-up antes de medir tempos para reduzir o custo de
  import/primeira chamada na comparação de velocidade entre métodos.

Notas e recomendações
---------------------
- Este repositório é didático. Para problemas práticos com muitos pontos,
  prefira abordagens numericamente mais estáveis: bases ortogonais (polinômios
  de Chebyshev), interpolação barycêntrica ou ajuste por mínimos quadrados
  com regularização.
- Se quiser exportar coeficientes ou salvar resultados, diga qual formato
  prefere (CSV, JSON, .npy) que adiciono uma opção `--save`/flag correspondente.

Exemplos rápidos
---------------
- Rodar demo e ver o caso mal condicionado (n grande):

```powershell
.\.venv\Scripts\python.exe .\main.py
```

- Rodar apenas os testes:

```powershell
.\.venv\Scripts\python.exe .\main.py --test
```
