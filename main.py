"""
Trabalho Prático: Interpolação Polinomial e Resolução de Sistemas Lineares
===========================================================================

Objetivo: Estudar a utilização eficiente de matrizes em Python, com foco
nas bibliotecas NumPy e SciPy para computação matemática.

Estrutura do código organizada conforme enunciado:
    1) RSEL Manual - Implementação própria de eliminação de Gauss
    2) RSEL com NumPy - Usando np.linalg.solve
    3) RSEL com SciPy - Usando scipy.linalg.solve
    4) Comparação e Validação dos Métodos

Uso:
    python main.py        # executa demonstrações
    python main.py --test # executa testes unitários
"""

import sys
import math
from time import perf_counter
from typing import List, Optional

# Importações opcionais (código funciona parcialmente sem elas)
try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy.linalg import solve as scipy_solve
except ImportError:
    scipy_solve = None


# =============================================================================
# TAREFA 1: IMPLEMENTAÇÃO MANUAL - RSEL SEM BIBLIOTECAS EXTERNAS
# =============================================================================
# Esta seção implementa o método de interpolação polinomial resolvendo
# o sistema linear Ax = b usando eliminação de Gauss com pivoteamento parcial.


def construir_matriz_vandermonde(pontos_x: List[float]) -> List[List[float]]:
    """
    Constrói a matriz de Vandermonde para interpolação polinomial.
    
    A matriz Vandermonde V é tal que V[i,j] = x[i]^j, onde:
    - Cada linha i corresponde a um ponto x[i]
    - Cada coluna j corresponde ao coeficiente a[j] do polinômio
    
    Ordem crescente: a0 + a1*x + a2*x^2 + ... + a_(n-1)*x^(n-1)
    
    Args:
        pontos_x: Lista de abscissas (coordenadas x dos pontos)
        
    Returns:
        Matriz Vandermonde como lista de listas (n x n)
    
    Exemplo:
        Para pontos_x = [0, 1, 2]:
        [[1, 0, 0],
         [1, 1, 1],
         [1, 2, 4]]
    """
    numero_pontos = len(pontos_x)
    matriz = []
    
    for x_atual in pontos_x:
        linha = []
        for potencia in range(numero_pontos):
            elemento = float(x_atual) ** potencia
            linha.append(elemento)
        matriz.append(linha)
    
    return matriz


def resolver_sistema_gauss(matriz_A: List[List[float]], 
                          vetor_b: List[float]) -> List[float]:
    """
    Resolve o sistema linear Ax = b usando eliminação de Gauss.
    
    Implementação com pivoteamento parcial para melhorar estabilidade numérica:
    - Triangularização: reduz a matriz à forma triangular superior
    - Retrosubstituição: resolve o sistema triangular
    
    Args:
        matriz_A: Matriz dos coeficientes (n x n)
        vetor_b: Vetor do lado direito (n elementos)
        
    Returns:
        Vetor solução x (n elementos)
        
    Raises:
        ValueError: Se a matriz for singular (pivot aproximadamente zero)
    """
    tamanho = len(matriz_A)
    
    # Cópias para não modificar os dados originais
    matriz_trabalho = [list(linha) for linha in matriz_A]
    vetor_trabalho = list(vetor_b)
    
    # FASE 1: Eliminação (triangularização)
    for coluna_pivot in range(tamanho):
        # Pivoteamento parcial: encontrar a linha com maior valor absoluto
        linha_com_maior_pivot = coluna_pivot
        valor_pivot_maximo = abs(matriz_trabalho[coluna_pivot][coluna_pivot])
        
        for linha_candidata in range(coluna_pivot + 1, tamanho):
            valor_candidato = abs(matriz_trabalho[linha_candidata][coluna_pivot])
            if valor_candidato > valor_pivot_maximo:
                valor_pivot_maximo = valor_candidato
                linha_com_maior_pivot = linha_candidata
        
        # Verificar se matriz é singular
        if valor_pivot_maximo < 1e-15:
            raise ValueError(
                f'Matriz singular: pivot na coluna {coluna_pivot} é '
                f'aproximadamente zero ({valor_pivot_maximo:.2e})'
            )
        
        # Trocar linhas se necessário
        if linha_com_maior_pivot != coluna_pivot:
            matriz_trabalho[coluna_pivot], matriz_trabalho[linha_com_maior_pivot] = \
                matriz_trabalho[linha_com_maior_pivot], matriz_trabalho[coluna_pivot]
            vetor_trabalho[coluna_pivot], vetor_trabalho[linha_com_maior_pivot] = \
                vetor_trabalho[linha_com_maior_pivot], vetor_trabalho[coluna_pivot]
        
        elemento_pivot = matriz_trabalho[coluna_pivot][coluna_pivot]
        
        # Eliminar elementos abaixo do pivot
        for linha_atual in range(coluna_pivot + 1, tamanho):
            fator_multiplicacao = matriz_trabalho[linha_atual][coluna_pivot] / elemento_pivot
            matriz_trabalho[linha_atual][coluna_pivot] = 0.0
            
            # Atualizar resto da linha
            for coluna_atual in range(coluna_pivot + 1, tamanho):
                matriz_trabalho[linha_atual][coluna_atual] -= \
                    fator_multiplicacao * matriz_trabalho[coluna_pivot][coluna_atual]
            
            vetor_trabalho[linha_atual] -= fator_multiplicacao * vetor_trabalho[coluna_pivot]
    
    # FASE 2: Retrosubstituição
    solucao = [0.0] * tamanho
    for linha in range(tamanho - 1, -1, -1):
        soma_parcial = vetor_trabalho[linha]
        
        # Subtrair contribuições das variáveis já conhecidas
        for coluna in range(linha + 1, tamanho):
            soma_parcial -= matriz_trabalho[linha][coluna] * solucao[coluna]
        
        solucao[linha] = soma_parcial / matriz_trabalho[linha][linha]
    
    return solucao


def interpolar_polinomio_manual(pontos_x: List[float], 
                                pontos_y: List[float]) -> List[float]:
    """
    Ajusta um polinômio interpolador usando resolução manual do sistema linear.
    
    Método:
        1. Constrói matriz de Vandermonde
        2. Resolve sistema Ax = b onde b = pontos_y
        3. Retorna coeficientes [a0, a1, ..., a_(n-1)]
    
    Args:
        pontos_x: Coordenadas x dos pontos conhecidos
        pontos_y: Coordenadas y dos pontos conhecidos
        
    Returns:
        Coeficientes do polinômio em ordem crescente de potência
        
    Exemplo:
        Para pontos (0,1), (1,2), (2,5):
        Retorna [1.0, 0.0, 1.0] representando p(x) = 1 + 0*x + 1*x^2
    """
    matriz_vandermonde = construir_matriz_vandermonde(pontos_x)
    coeficientes = resolver_sistema_gauss(matriz_vandermonde, pontos_y)
    return coeficientes


# =============================================================================
# TAREFA 2: RESOLUÇÃO COM NUMPY
# =============================================================================
# Usa a função np.linalg.solve do NumPy para resolver o mesmo sistema linear.


def interpolar_polinomio_numpy(pontos_x: List[float], 
                               pontos_y: List[float]) -> Optional[List[float]]:
    """
    Ajusta um polinômio interpolador usando NumPy (np.linalg.solve).
    
    Vantagens:
        - Implementação otimizada e testada
        - Usa rotinas LAPACK (altamente eficientes)
        - Melhor estabilidade numérica em casos complexos
    
    Args:
        pontos_x: Coordenadas x dos pontos conhecidos
        pontos_y: Coordenadas y dos pontos conhecidos
        
    Returns:
        Coeficientes do polinômio, ou None se NumPy não disponível
    """
    if np is None:
        return None
    
    numero_pontos = len(pontos_x)
    array_x = np.array(pontos_x)
    array_y = np.array(pontos_y, dtype=float)
    
    # np.vander com increasing=True: mantém ordem crescente de potências
    matriz_vandermonde = np.vander(array_x, N=numero_pontos, increasing=True)
    
    coeficientes_array = np.linalg.solve(matriz_vandermonde, array_y)
    coeficientes = coeficientes_array.tolist()
    
    return coeficientes


# =============================================================================
# TAREFA 3: RESOLUÇÃO COM SCIPY
# =============================================================================
# Usa scipy.linalg.solve para resolver o sistema linear.


def interpolar_polinomio_scipy(pontos_x: List[float], 
                               pontos_y: List[float]) -> Optional[List[float]]:
    """
    Ajusta um polinômio interpolador usando SciPy (scipy.linalg.solve).
    
    Diferenças em relação ao NumPy:
        - Pode usar diferentes métodos de decomposição
        - Oferece mais opções de controle (assume_a, check_finite)
        - Útil para problemas especializados (matrizes esparsas, bandas)
    
    Args:
        pontos_x: Coordenadas x dos pontos conhecidos
        pontos_y: Coordenadas y dos pontos conhecidos
        
    Returns:
        Coeficientes do polinômio, ou None se SciPy não disponível
    """
    if scipy_solve is None:
        return None
    
    numero_pontos = len(pontos_x)
    
    # Construir matriz mesmo sem NumPy (fallback para listas)
    if np is not None:
        array_x = np.array(pontos_x)
        array_y = np.array(pontos_y, dtype=float)
        matriz_vandermonde = np.vander(array_x, N=numero_pontos, increasing=True)
    else:
        matriz_vandermonde = construir_matriz_vandermonde(pontos_x)
        array_y = list(pontos_y)
    
    coeficientes_array = scipy_solve(matriz_vandermonde, array_y)
    coeficientes = coeficientes_array.tolist()
    
    return coeficientes


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================


def avaliar_polinomio(coeficientes: List[float], valor_x: float) -> float:
    """
    Avalia polinômio p(x) usando o método de Horner.
    
    O método de Horner é numericamente estável e eficiente:
    - Complexidade: O(n) operações
    - Menos propagação de erros que avaliação direta
    
    Para p(x) = a0 + a1*x + a2*x^2 + a3*x^3:
    Horner: p(x) = a0 + x*(a1 + x*(a2 + x*a3))
    
    Args:
        coeficientes: [a0, a1, ..., a_n] em ordem crescente
        valor_x: Ponto onde avaliar o polinômio
        
    Returns:
        Valor de p(x)
    """
    resultado = 0.0
    
    # Percorrer coeficientes do maior para o menor grau
    for coeficiente in reversed(coeficientes):
        resultado = resultado * valor_x + coeficiente
    
    return resultado


def imprimir_matriz_formatada(matriz: List[List[float]], titulo: str = "Matriz"):
    """Imprime matriz com formatação legível."""
    print(f"\n{titulo}:")
    for linha in matriz:
        valores_formatados = [f'{valor:10.6g}' for valor in linha]
        print("  [" + ", ".join(valores_formatados) + "]")


def calcular_numero_condicao(pontos_x: List[float]) -> Optional[float]:
    """
    Calcula o número de condição da matriz de Vandermonde.
    
    O número de condição indica quão sensível é o sistema a erros:
    - κ(A) ≈ 1: bem condicionado
    - κ(A) > 10^12: mal condicionado (resultados não confiáveis)
    
    Returns:
        Número de condição, ou None se NumPy não disponível
    """
    if np is None:
        return None
    
    numero_pontos = len(pontos_x)
    array_x = np.array(pontos_x)
    matriz_vandermonde = np.vander(array_x, N=numero_pontos, increasing=True)
    
    try:
        numero_condicao = float(np.linalg.cond(matriz_vandermonde))
        return numero_condicao
    except Exception:
        return None


# =============================================================================
# TAREFA 4: COMPARAÇÃO E VALIDAÇÃO DOS MÉTODOS
# =============================================================================


def medir_tempo_execucao(funcao_solver, repeticoes: int = 5):
    """
    Mede tempo médio de execução de uma função solver.
    
    Estratégia:
        1. Warm-up: 1 execução descartada (compilação JIT, cache)
        2. Medições: múltiplas execuções com perf_counter
        3. Retorna média aritmética dos tempos
    
    Args:
        funcao_solver: Função sem argumentos que executa o solver
        repeticoes: Número de repetições para média
        
    Returns:
        (tempo_medio_segundos, ultimo_resultado)
    """
    # Warm-up
    try:
        funcao_solver()
    except Exception:
        pass  # Ignorar falhas no warm-up (solver pode não estar disponível)
    
    tempos_medidos = []
    ultimo_resultado = None
    
    for _ in range(repeticoes):
        tempo_inicio = perf_counter()
        ultimo_resultado = funcao_solver()
        tempo_fim = perf_counter()
        tempos_medidos.append(tempo_fim - tempo_inicio)
    
    tempo_medio = sum(tempos_medidos) / len(tempos_medidos)
    return tempo_medio, ultimo_resultado


def comparar_metodos_interpolacao(pontos_x: List[float], pontos_y: List[float]):
    """
    Compara os três métodos de interpolação lado a lado.
    
    Métricas avaliadas:
        - Coeficientes obtidos
        - Tempo de execução
        - Diferenças entre métodos (norma infinito)
        - Erro de interpolação nos pontos originais
        - Número de condição da matriz
    
    Args:
        pontos_x: Coordenadas x dos pontos
        pontos_y: Coordenadas y dos pontos
    """
    numero_pontos = len(pontos_x)
    
    print('\n' + '=' * 75)
    print(f' COMPARAÇÃO DOS TRÊS MÉTODOS — {numero_pontos} pontos')
    print('=' * 75)
    
    # Mostrar pontos de entrada
    print('\nPontos de interpolação (x, y):')
    for x_i, y_i in zip(pontos_x, pontos_y):
        print(f'  ({x_i:10.6g}, {y_i:10.6g})')
    
    # Calcular número de condição (se possível)
    numero_condicao = calcular_numero_condicao(pontos_x)
    if numero_condicao is not None:
        print(f'\nNúmero de condição da matriz de Vandermonde: {numero_condicao:.3e}')
        if numero_condicao > 1e12:
            print('  ⚠️  ATENÇÃO: Matriz muito mal condicionada!')
            print('      Resultados podem ter baixa precisão numérica.')
    
    # -------------------------------------------------------------------------
    # MÉTODO 1: Manual (Eliminação de Gauss)
    # -------------------------------------------------------------------------
    tempo_inicio = perf_counter()
    coeficientes_manual = interpolar_polinomio_manual(pontos_x, pontos_y)
    tempo_manual = perf_counter() - tempo_inicio
    
    # -------------------------------------------------------------------------
    # MÉTODO 2: NumPy
    # -------------------------------------------------------------------------
    coeficientes_numpy = None
    tempo_numpy = None
    if np is not None:
        array_x = np.array(pontos_x)
        array_y = np.array(pontos_y, dtype=float)
        matriz_vander = np.vander(array_x, N=numero_pontos, increasing=True)
        
        tempo_numpy, resultado = medir_tempo_execucao(
            lambda: np.linalg.solve(matriz_vander, array_y),
            repeticoes=7
        )
        coeficientes_numpy = resultado.tolist()
    
    # -------------------------------------------------------------------------
    # MÉTODO 3: SciPy
    # -------------------------------------------------------------------------
    coeficientes_scipy = None
    tempo_scipy = None
    if scipy_solve is not None and np is not None:
        tempo_scipy, resultado = medir_tempo_execucao(
            lambda: scipy_solve(matriz_vander, array_y),
            repeticoes=7
        )
        coeficientes_scipy = resultado.tolist()
    
    # -------------------------------------------------------------------------
    # Apresentação dos coeficientes
    # -------------------------------------------------------------------------
    print('\n' + '-' * 75)
    print(' COEFICIENTES OBTIDOS')
    print('-' * 75)
    
    def mostrar_coeficientes(nome_metodo: str, coefs: Optional[List[float]], 
                            max_exibir: int = 6):
        """Formata e exibe coeficientes (trunca se muito longo)."""
        if coefs is None:
            print(f'\n{nome_metodo}: (não disponível)')
            return
        
        print(f'\n{nome_metodo}:')
        num_coefs = len(coefs)
        
        if num_coefs <= max_exibir:
            for indice, valor in enumerate(coefs):
                print(f'  a[{indice:2d}] = {valor:14.8g}')
        else:
            # Mostrar primeiros 3 e últimos 3
            for indice in range(3):
                print(f'  a[{indice:2d}] = {coefs[indice]:14.8g}')
            print('  ...')
            for indice in range(num_coefs - 3, num_coefs):
                print(f'  a[{indice:2d}] = {coefs[indice]:14.8g}')
    
    mostrar_coeficientes('Método Manual (Gauss)', coeficientes_manual)
    mostrar_coeficientes('Método NumPy', coeficientes_numpy)
    mostrar_coeficientes('Método SciPy', coeficientes_scipy)
    
    # -------------------------------------------------------------------------
    # Análise de diferenças entre métodos
    # -------------------------------------------------------------------------
    print('\n' + '-' * 75)
    print(' ANÁLISE DE ESTABILIDADE NUMÉRICA')
    print('-' * 75)
    
    def norma_infinito(vetor: List[float]) -> float:
        """Retorna max(|x_i|) para x_i em vetor."""
        return max(abs(valor) for valor in vetor)
    
    def diferenca_maxima(vetor_a: List[float], vetor_b: List[float]) -> float:
        """Retorna max(|a_i - b_i|)."""
        return max(abs(a - b) for a, b in zip(vetor_a, vetor_b))
    
    print(f'\nNorma ∞ dos coeficientes:')
    print(f'  Manual: {norma_infinito(coeficientes_manual):.6e}')
    if coeficientes_numpy is not None:
        print(f'  NumPy : {norma_infinito(coeficientes_numpy):.6e}')
    if coeficientes_scipy is not None:
        print(f'  SciPy : {norma_infinito(coeficientes_scipy):.6e}')
    
    if coeficientes_numpy is not None:
        diff_manual_numpy = diferenca_maxima(coeficientes_manual, coeficientes_numpy)
        print(f'\nDiferença máxima |Manual - NumPy|: {diff_manual_numpy:.6e}')
    
    if coeficientes_scipy is not None and coeficientes_numpy is not None:
        diff_numpy_scipy = diferenca_maxima(coeficientes_numpy, coeficientes_scipy)
        print(f'Diferença máxima |NumPy - SciPy|: {diff_numpy_scipy:.6e}')
    
    # -------------------------------------------------------------------------
    # Tempos de execução
    # -------------------------------------------------------------------------
    print('\n' + '-' * 75)
    print(' DESEMPENHO COMPUTACIONAL')
    print('-' * 75)
    print(f'\nTempo médio de execução:')
    print(f'  Manual: {tempo_manual:.6f} s')
    if tempo_numpy is not None:
        speedup_numpy = tempo_manual / tempo_numpy
        print(f'  NumPy : {tempo_numpy:.6f} s  (speedup: {speedup_numpy:.1f}x)')
    if tempo_scipy is not None:
        speedup_scipy = tempo_manual / tempo_scipy
        print(f'  SciPy : {tempo_scipy:.6f} s  (speedup: {speedup_scipy:.1f}x)')
    
    # -------------------------------------------------------------------------
    # Validação: erro de interpolação
    # -------------------------------------------------------------------------
    print('\n' + '-' * 75)
    print(' VALIDAÇÃO: ERRO DE INTERPOLAÇÃO NOS PONTOS ORIGINAIS')
    print('-' * 75)
    
    def calcular_erro_maximo(coeficientes: List[float]) -> float:
        """Calcula max|p(x_i) - y_i|."""
        erro_maximo = 0.0
        for x_i, y_i in zip(pontos_x, pontos_y):
            valor_interpolado = avaliar_polinomio(coeficientes, x_i)
            erro = abs(valor_interpolado - y_i)
            erro_maximo = max(erro_maximo, erro)
        return erro_maximo
    
    print('\nErro máximo |p(x_i) - y_i|:')
    erro_manual = calcular_erro_maximo(coeficientes_manual)
    print(f'  Manual: {erro_manual:.6e}')
    
    if coeficientes_numpy is not None:
        erro_numpy = calcular_erro_maximo(coeficientes_numpy)
        print(f'  NumPy : {erro_numpy:.6e}')
    
    if coeficientes_scipy is not None:
        erro_scipy = calcular_erro_maximo(coeficientes_scipy)
        print(f'  SciPy : {erro_scipy:.6e}')
    
    print('\n' + '=' * 75 + '\n')


# =============================================================================
# DEMONSTRAÇÕES E EXEMPLOS
# =============================================================================


def demonstracao_passo_a_passo():
    """
    Demonstração didática mostrando construção e resolução passo-a-passo.
    
    Exemplo simples: 3 pontos (0,1), (1,2), (2,5)
    Polinômio esperado: p(x) = 1 + x^2 (coeficientes [1, 0, 1])
    """
    print('\n' + '=' * 75)
    print(' DEMONSTRAÇÃO: Construção e Resolução do Sistema Linear')
    print('=' * 75)
    
    pontos_x = [0.0, 1.0, 2.0]
    pontos_y = [1.0, 2.0, 5.0]
    
    print('\nProblema: Encontrar polinômio p(x) que passa pelos pontos:')
    for x_i, y_i in zip(pontos_x, pontos_y):
        print(f'  ({x_i}, {y_i})')
    
    # Construir matriz de Vandermonde
    matriz_vandermonde = construir_matriz_vandermonde(pontos_x)
    imprimir_matriz_formatada(matriz_vandermonde, "Matriz de Vandermonde")
    
    print(f'\nVetor do lado direito (valores y):')
    print(f'  {pontos_y}')
    
    print('\nResolvendo sistema Ax = b usando eliminação de Gauss...')
    coeficientes = interpolar_polinomio_manual(pontos_x, pontos_y)
    
    print(f'\nCoeficientes obtidos:')
    for indice, valor in enumerate(coeficientes):
        print(f'  a[{indice}] = {valor:.8g}')
    
    print(f'\nPolinômio resultante:')
    termos = []
    for indice, coef in enumerate(coeficientes):
        if abs(coef) < 1e-10:
            continue  # Pular termos próximos de zero
        if indice == 0:
            termos.append(f'{coef:.3g}')
        elif indice == 1:
            termos.append(f'{coef:.3g}*x')
        else:
            termos.append(f'{coef:.3g}*x^{indice}')
    print(f'  p(x) = {" + ".join(termos)}')
    
    print('\nVerificação (avaliando nos pontos originais):')
    for x_i, y_i in zip(pontos_x, pontos_y):
        valor_calculado = avaliar_polinomio(coeficientes, x_i)
        erro = abs(valor_calculado - y_i)
        print(f'  p({x_i}) = {valor_calculado:.8g}  (esperado: {y_i}, erro: {erro:.2e})')
    
    print('=' * 75)


def exemplo_bem_condicionado():
    """Exemplo com poucos pontos (sistema bem condicionado)."""
    print('\n' + '=' * 75)
    print(' EXEMPLO 1: Sistema Bem Condicionado (4 pontos)')
    print('=' * 75)
    
    pontos_x = [0.0, 1.0, 2.0, 3.0]
    pontos_y = [math.sin(x) for x in pontos_x]
    
    comparar_metodos_interpolacao(pontos_x, pontos_y)


def exemplo_mal_condicionado(numero_pontos: int = 16):
    """
    Exemplo com muitos pontos equiespaçados (mal condicionado).
    
    Matrizes de Vandermonde com nós equiespaçados são notoriamente
    mal condicionadas. Para n grande, pequenas perturbações causam
    grandes variações nos coeficientes.
    
    Args:
        numero_pontos: Quantidade de pontos (padrão 16)
    """
    print('\n' + '=' * 75)
    print(f' EXEMPLO 2: Sistema Mal Condicionado ({numero_pontos} pontos equiespaçados)')
    print('=' * 75)
    print('\nObservação: Vandermonde com nós equiespaçados é mal condicionada.')
    print('Para melhor condicionamento, use nós de Chebyshev ou bases ortogonais.')
    
    # Gerar pontos equiespaçados em [0, 1]
    pontos_x = [i / (numero_pontos - 1) for i in range(numero_pontos)]
    pontos_y = [math.sin(x) for x in pontos_x]
    
    comparar_metodos_interpolacao(pontos_x, pontos_y)


def executar_demonstracoes():
    """Executa todas as demonstrações em sequência."""
    demonstracao_passo_a_passo()
    exemplo_bem_condicionado()
    exemplo_mal_condicionado(numero_pontos=16)


# =============================================================================
# TESTES UNITÁRIOS
# =============================================================================


import unittest


class TestesInterpolacao(unittest.TestCase):
    """Testes automatizados para validar implementações."""
    
    def test_matriz_vandermonde_3_pontos(self):
        """Testa construção da matriz de Vandermonde para 3 pontos."""
        pontos_x = [0.0, 1.0, 2.0]
        matriz = construir_matriz_vandermonde(pontos_x)
        
        esperado = [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 4.0]
        ]
        
        for linha_obtida, linha_esperada in zip(matriz, esperado):
            for valor_obtido, valor_esperado in zip(linha_obtida, linha_esperada):
                self.assertAlmostEqual(valor_obtido, valor_esperado, places=10)
    
    def test_interpolacao_manual_parabola(self):
        """Testa interpolação de uma parábola: p(x) = 1 + x^2."""
        pontos_x = [0.0, 1.0, 2.0]
        pontos_y = [1.0, 2.0, 5.0]  # y = 1 + x^2
        
        coeficientes = interpolar_polinomio_manual(pontos_x, pontos_y)
        
        # Coeficientes esperados: [1, 0, 1]
        self.assertAlmostEqual(coeficientes[0], 1.0, places=10)
        self.assertAlmostEqual(coeficientes[1], 0.0, places=10)
        self.assertAlmostEqual(coeficientes[2], 1.0, places=10)
    
    def test_comparacao_manual_numpy(self):
        """Testa se Manual e NumPy produzem resultados equivalentes."""
        if np is None:
            self.skipTest('NumPy não disponível')
        
        pontos_x = [0.0, 1.0, 2.0, 3.0]
        pontos_y = [0.0, 1.0, 8.0, 27.0]  # y = x^3
        
        coefs_manual = interpolar_polinomio_manual(pontos_x, pontos_y)
        coefs_numpy = interpolar_polinomio_numpy(pontos_x, pontos_y)
        
        for coef_m, coef_n in zip(coefs_manual, coefs_numpy):
            self.assertAlmostEqual(coef_m, coef_n, places=10)
    
    def test_avaliacao_polinomio_horner(self):
        """Testa avaliação usando método de Horner."""
        # p(x) = 1 + 2x + 3x^2
        coeficientes = [1.0, 2.0, 3.0]
        
        # p(2) = 1 + 2*2 + 3*2^2 = 1 + 4 + 12 = 17
        valor = avaliar_polinomio(coeficientes, 2.0)
        self.assertAlmostEqual(valor, 17.0, places=10)


def executar_testes():
    """Executa a suite de testes unitários."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestesInterpolacao)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('--test', 'test'):
        # Modo teste
        resultado = executar_testes()
        sys.exit(0 if resultado.wasSuccessful() else 1)
    else:
        # Modo demonstração
        executar_demonstracoes()
