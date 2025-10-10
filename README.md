# Interpolação polinomial — estudo comparativo: implementação manual vs NumPy vs SciPy

Objetivo
--------
Estudar o uso de matrizes em Python para resolver sistemas lineares aplicados à
interpolação polinomial. Comparar uma implementação didática de eliminação de
Gauss com as rotinas otimizadas de NumPy e SciPy, avaliando corretude, tempo e
estabilidade numérica.

Como executar
-------------
1. Crie um ambiente virtual (recomendado):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install numpy scipy
```

2. Rode o demo:

```powershell
python .\demo.py
```

O `demo.py` imprime uma demonstração passo-a-passo, comparações entre métodos
e um caso mal condicionado (pontos equiespaçados) para evidenciar diferenças
numéricas.

O que observar
--------------
- Para poucos pontos bem distribuídos, os três métodos produzem coeficientes
  equivalentes (diferenças ~ 1e-15) e erro de interpolação nos pontos ~ 0.
- Para muitos pontos equiespaçados (Vandermonde mal condicionado), o número
  de condição cresce exponencialmente. Os coeficientes podem divergir entre
  métodos; entretanto, o polinômio ainda geralmente passa pelos pontos (erro
  nos pontos pequeno) devido à natureza do problema de interpolação.
- Não conte o custo de import de uma biblioteca (SciPy) quando comparar
  tempos: o `demo.py` faz um warm-up e mede apenas a chamada de resolução.

Arquivos
--------
- `main.py`: implementações de gaussian_elimination, construção da Vandermonde,
  wrappers para NumPy e SciPy e função de avaliação do polinômio.
- `demo.py`: scripts de demonstração, medições e legendas explicativas.

Testes
------
Há um arquivo de testes básico em `tests/test_main.py` que pode ser executado
com `python -m pytest` se desejar (pytest recomendado) — caso não tenha, use
`unittest` com `python -m unittest`.

Observações finais
------------------
Este repositório é pensado para fins didáticos. Para aplicações numéricas
robustas de interpolação em muitos pontos, prefira métodos baseados em bases
ortogonais (por exemplo, Chebyshev), interpolação barycêntrica ou ajuste
por mínimos quadrados com base adequada.
# Vetores e Matrizes em Python — Interpolação Polinomial

Este repositório contém uma implementação didática de interpolação polinomial usando
resolução de sistemas lineares (Vandermonde) e comparação entre:

- Implementação manual (eliminação de Gauss com pivoteamento parcial)
- NumPy (np.linalg.solve)
- SciPy (scipy.linalg.solve) — opcional

Arquivos principais:
- `main.py`: funções limpas e testáveis (solver manual, montagem de Vandermonde, avaliações)
- `demo.py`: scripts de demonstração e comparação (mantido separado para não poluir `main.py`)

Como executar (Windows PowerShell):

1. Criar e usar um ambiente virtual (recomendado):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # se sua política de execução permitir
# ou execute diretamente com o python do venv: .\.venv\Scripts\python.exe script.py
```

2. Instalar dependências (opcional — necessário para comparar com NumPy/SciPy):

```powershell
pip install --upgrade pip
pip install numpy scipy
```

3. Rodar demo:

```powershell
python .\demo.py
# ou: .\.venv\Scripts\python.exe .\demo.py
```

Como rodar os testes:

O repositório pode incluir testes unitários com `unittest`. Para executar todos os testes:

```powershell
#.\.venv\Scripts\python.exe -m unittest discover -v
```

Notas:
- Mantenha `main.py` focado nas funções; use `demo.py` para scripts interativos/prints.
- Para projetos maiores, considere mover testes para `tests/` e usar `pytest`.