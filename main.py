"""main.py

Implementação didática de interpolação polinomial por resolução de sistemas lineares
(com eliminação de Gauss), comparação com NumPy e SciPy, demonstrações e testes.

Use:
  python main.py        # executa demo
  python main.py --test # executa testes
"""

from typing import List, Optional
import sys
import math
from time import perf_counter

try:
    import numpy as np
except Exception:
    np = None

try:
    from scipy.linalg import solve as scipy_solve  # type: ignore
except Exception:
    scipy_solve = None


def vandermonde_matrix(x: List[float]) -> List[List[float]]:
    """Gera a matriz de Vandermonde (ordem crescente).

    A é uma matriz n x n tal que A[i,j] = x[i]**j. Usamos ordem crescente
    (a0 + a1 x + a2 x^2 + ...) para ficar consistente com Horner usado
    em evaluate_polynomial.

    Args:
        x: lista de abscissas (float)

    Returns:
        Matriz (lista de listas) n x n.
    """
    n = len(x)
    return [[float(xi) ** j for j in range(n)] for xi in x]


def gaussian_elimination(A: List[List[float]], b: List[float]) -> List[float]:
    """Resolve o sistema linear Ax = b usando eliminação de Gauss.

    Implementação didática (listas nativas) com pivoteamento parcial para
    melhorar estabilidade numérica. Retorna a solução x como lista de floats.

    Erros:
        ValueError: se o pivot encontrado for (quase) zero.
    """
    n = len(A)
    # copia defensiva para não modificar A/b originais
    M = [list(map(float, row)) for row in A]
    c = [float(v) for v in b]

    # Eliminação (triangularização)
    for k in range(n):
        # pivoteamento parcial: escolher a linha com maior |M[i][k]| para reduzir
        # erros por divisão quando o pivot é pequeno.
        max_row = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[max_row][k]) < 1e-15:
            raise ValueError('Matriz singular ou quase singular (pivot ~= 0)')
        if max_row != k:
            M[k], M[max_row] = M[max_row], M[k]
            c[k], c[max_row] = c[max_row], c[k]

        pivot = M[k][k]
        # zerar abaixo do pivot
        for i in range(k + 1, n):
            factor = M[i][k] / pivot
            M[i][k] = 0.0
            for j in range(k + 1, n):
                M[i][j] -= factor * M[k][j]
            c[i] -= factor * c[k]

    # Retrosubstituição
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = c[i]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x


def fit_polynomial_manual(x: List[float], y: List[float]) -> List[float]:
    return gaussian_elimination(vandermonde_matrix(x), y)


def fit_polynomial_numpy(x: List[float], y: List[float]) -> Optional[List[float]]:
    if np is None:
        return None
    A = np.vander(np.array(x), N=len(x), increasing=True)
    return np.linalg.solve(A, np.array(y, dtype=float)).tolist()


def fit_polynomial_scipy(x: List[float], y: List[float]) -> Optional[List[float]]:
    if scipy_solve is None:
        return None
    if np is None:
        A = vandermonde_matrix(x)
        y_arr = list(y)
    else:
        A = np.vander(np.array(x), N=len(x), increasing=True)
        y_arr = np.array(y, dtype=float)
    return scipy_solve(A, y_arr).tolist()


def evaluate_polynomial(coeffs: List[float], x: float) -> float:
    s = 0.0
    for a in reversed(coeffs):
        s = s * x + a
    return s


def _print_matrix(M: List[List[float]]):
    """Imprime matriz de forma compacta (valores formatados)."""
    for row in M:
        print('  ', ['{:.6g}'.format(v) for v in row])


def demo_gauss_steps():
    """Demonstração curta mostrando construção de Vandermonde e solução."""
    print('\n' + '=' * 70)
    print(' DEMONSTRAÇÃO: eliminação de Gauss (passo-a-passo)')
    print('=' * 70)
    x = [0.0, 1.0, 2.0]
    y = [1.0, 2.0, 5.0]
    A = vandermonde_matrix(x)
    print('\nMatriz Vandermonde (A):')
    _print_matrix(A)
    print('\nVetor b = y:')
    print(' ', y)
    coeffs = fit_polynomial_manual(x, y)
    print('\nCoeficientes obtidos (a0..a2):')
    print('  ', [f'{v:.6g}' for v in coeffs])
    print('\nVerificação (avaliar p(x) nos pontos):')
    for xi, yi in zip(x, y):
        print(f'  p({xi}) = {evaluate_polynomial(coeffs, xi):.6g}  (esperado {yi})')
    print('=' * 70)


def _measure_solve(func, repeats=5):
    try:
        func()
    except Exception:
        pass
    times = []
    res = None
    for _ in range(repeats):
        t0 = perf_counter()
        res = func()
        t1 = perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times), res


def compare_methods(x: List[float], y: List[float]):
    """Compara as 3 abordagens e imprime resultados formatados.

    - calcula coeficientes com: manual, NumPy (se disponível), SciPy (se disponível)
    - mede tempos (múltiplas repetições, com warm-up)
    - imprime coeficientes arredondados e diferenças
    - imprime erro máximo de interpolação nos pontos
    """
    n = len(x)
    print('\n' + '=' * 70)
    print(f' COMPARAÇÃO DE MÉTODOS — n = {n} pontos')
    print('=' * 70)

    print('\nPontos (x, y):')
    for xi, yi in zip(x, y):
        print(f'  ({xi:.6g}, {yi:.6g})')

    # manual (medição simples)
    t0 = perf_counter()
    cm = fit_polynomial_manual(x, y)
    t_manual = perf_counter() - t0

    # NumPy
    cn = None
    tn = None
    if np is not None:
        A = np.vander(np.array(x), N=n, increasing=True)
        tn, r = _measure_solve(lambda: np.linalg.solve(A, np.array(y, dtype=float)), repeats=7)
        cn = r.tolist()

    # SciPy
    cs = None
    ts = None
    if scipy_solve is not None and np is not None:
        ts, r = _measure_solve(lambda: scipy_solve(A, np.array(y, dtype=float)), repeats=7)
        cs = r.tolist()

    # Helper para apresentação de vetores longos
    def present_coeffs(name: str, v: Optional[List[float]], max_show: int = 6):
        if v is None:
            print(f'  {name}: (não disponível)')
            return
        m = len(v)
        # exibir índice, valor arredondado em uma tabela; truncar se muito longo
        print(f'  {name} (n={m}):')
        if m <= max_show:
            for i, val in enumerate(v):
                print(f'    a[{i:2d}] = {val:.6g}')
        else:
            # mostrar primeiros 3 e últimos 3
            for i in range(3):
                print(f'    a[{i:2d}] = {v[i]:.6g}')
            print('    ...')
            for i in range(m - 3, m):
                print(f'    a[{i:2d}] = {v[i]:.6g}')

    print('\nCoeficientes (resumo):')
    present_coeffs('Manual', cm)
    present_coeffs('NumPy ', cn)
    present_coeffs('SciPy ', cs)

    # mostrar normas e diferenças resumidas
    def linf_norm(vec):
        return max(abs(v) for v in vec)

    # imprimir normas e diferenças (se disponíveis)
    if cn is not None:
        diff_mn = [cm_i - cn_i for cm_i, cn_i in zip(cm, cn)]
        print('\nResumo de estabilidade:')
        print(f'  Norma infinito dos coeficientes (manual): {linf_norm(cm):.3e}')
        print(f'  Norma infinito dos coeficientes (numpy) : {linf_norm(cn):.3e}')
        print(f'  Norma infinito da diferença (manual - numpy): {linf_norm(diff_mn):.3e}')
    if cs is not None and cn is not None:
        diff_ns = [cn_i - cs_i for cn_i, cs_i in zip(cn, cs)]
        print(f'  Norma infinito da diferença (numpy - scipy): {linf_norm(diff_ns):.3e}')


    print('\nTempos médios (s) — média de várias execuções (warm-up excluído):')
    print(f'  Manual: {t_manual:.6f}')
    if tn is not None:
        print(f'  NumPy : {tn:.6f}')
    if ts is not None:
        print(f'  SciPy : {ts:.6f}')

    # diferenças
    def max_diff(a, b):
        return max(abs(ai - bi) for ai, bi in zip(a, b))

    if cn is not None:
        print('\n  Diferença máxima Manual vs NumPy: {:.3e}'.format(max_diff(cm, cn)))
    if cs is not None and cn is not None:
        print('  Diferença máxima NumPy vs SciPy: {:.3e}'.format(max_diff(cn, cs)))

    # erro de interpolação nos pontos
    def max_err(coeffs):
        return max(abs(evaluate_polynomial(coeffs, xi) - yi) for xi, yi in zip(x, y))

    print('\nErro máximo nos pontos:')
    print('  Manual:', '{:.3e}'.format(max_err(cm)))
    if cn is not None:
        print('  NumPy :', '{:.3e}'.format(max_err(cn)))
    if cs is not None:
        print('  SciPy :', '{:.3e}'.format(max_err(cs)))
    print('=' * 70)


def demo_ill_conditioned(n: int = 12):
    print('\n=== Exemplo: Vandermonde mal condicionado (equispaced) ===')
    x = [i / (n - 1) for i in range(n)]
    y = [math.sin(xi) for xi in x]
    if np is not None:
        A_np = np.vander(np.array(x), N=n, increasing=True)
        try:
            cond = float(np.linalg.cond(A_np))
        except Exception:
            cond = None
    else:
        cond = None

    if cond is not None:
        print(f'Número de condição estimado da Vandermonde: {cond:.3e}')
        if cond > 1e12:
            print('  * ATENÇÃO: matriz muito mal condicionada; coeficientes podem divergir')

    compare_methods(x, y)


def main_demo():
    demo_gauss_steps()
    x2 = [0.0, 1.0, 2.0, 3.0]
    y2 = [math.sin(xi) for xi in x2]
    compare_methods(x2, y2)
    demo_ill_conditioned(n=16)


### --- testes integrados ---
import unittest


class _InternalTests(unittest.TestCase):
    def test_vandermonde_and_gauss(self):
        x = [0.0, 1.0, 2.0]
        y = [1.0, 2.0, 5.0]
        coeffs = fit_polynomial_manual(x, y)
        self.assertAlmostEqual(coeffs[0], 1.0)
        self.assertAlmostEqual(coeffs[1], 0.0)
        self.assertAlmostEqual(coeffs[2], 1.0)

    def test_compare_with_numpy(self):
        if np is None:
            self.skipTest('NumPy não disponível')
        x = [0.0, 1.0, 2.0, 3.0]
        y = [0.0, 1.0, 8.0, 27.0]
        c_manual = fit_polynomial_manual(x, y)
        c_numpy = fit_polynomial_numpy(x, y)
        for a, b in zip(c_manual, c_numpy):
            self.assertAlmostEqual(a, b, places=10)


def _run_tests():
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(_InternalTests)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('--test', 'test'):
        res = _run_tests()
        sys.exit(0 if res.wasSuccessful() else 1)
    else:
        main_demo()
