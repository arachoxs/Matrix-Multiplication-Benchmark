#include <iostream>
#include <vector>
#include <chrono> // Para medir el tiempo
#include <random> // Para generar números aleatorios
#include <cmath>  // Para comparar doubles con tolerancia
#include <omp.h>

using namespace std;
using namespace std::chrono;

// Función para llenar una matriz con números aleatorios basados en una semilla
void llenarMatriz(vector<vector<double>> &matriz, int N, int semilla)
{
    mt19937 gen(semilla);
    uniform_real_distribution<double> dis(1.0, 10.0);

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            matriz[i][j] = dis(gen);
        }
    }
}

void matrizTranspuesta(const vector<vector<double>> &A, vector<vector<double>> &AT, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            AT[j][i] = A[i][j];
        }
    }
}

int naiveMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            double sum = 0.0; // Variable temporal para acumular la suma de productos
            for (int k = 0; k < N; k++)
            {
                sum += A[i][k] * B[k][j]; // A cambia entre la fila i y la columna k, B cambia entre la fila k y la columna j
            }
            C[i][j] = sum;
        }
    }
    return 0;
}

int transpuestaMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &BT, vector<vector<double>> &C, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            double sum = 0.0; // Variable temporal para acumular la suma de productos
            for (int k = 0; k < N; k++)
            {
                sum += A[i][k] * BT[j][k]; // A cambia entre la fila i y la columna k, BT cambia entre la fila j y la columna k
            }
            C[i][j] = sum;
        }
    }
    return 0;
}

int loopSwapMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int k = 0; k < N; k++)
        {
            double temp = A[i][k]; // Variable temporal para almacenar el valor de A[i][k]
            for (int j = 0; j < N; j++)
            {
                C[i][j] += temp * B[k][j]; // Acumular el producto en C[i][j]
            }
        }
    }
    return 0;
}

int loopSwapParallelMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N)
{
#pragma omp parallel for
    for (int i = 0; i < N; i++)
    {
        for (int k = 0; k < N; k++)
        {
            double temp = A[i][k]; // Variable temporal para almacenar el valor de A[i][k]
            for (int j = 0; j < N; j++)
            {
                C[i][j] += temp * B[k][j]; // Acumular el producto en C[i][j]
            }
        }
    }
    return 0;
}

int tilingMultiplication(const vector<vector<double>> &A, const vector<vector<double>> &B, vector<vector<double>> &C, int N, int tileSize)
{
    for (int ii = 0; ii < N; ii += tileSize)
    {
        int iMax = (ii + tileSize < N) ? (ii + tileSize) : N;
        for (int kk = 0; kk < N; kk += tileSize)
        {
            int kMax = (kk + tileSize < N) ? (kk + tileSize) : N;
            for (int jj = 0; jj < N; jj += tileSize)
            {
                int jMax = (jj + tileSize < N) ? (jj + tileSize) : N;

                for (int i = ii; i < iMax; i++)
                {
                    for (int k = kk; k < kMax; k++)
                    {
                        double temp = A[i][k];
                        for (int j = jj; j < jMax; j++)
                        {
                            C[i][j] += temp * B[k][j];
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int reiniciarMatriz(vector<vector<double>> &C, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            C[i][j] = 0.0;
        }
    }
    return 0;
}

bool matricesIguales(const vector<vector<double>> &M1, const vector<vector<double>> &M2, int N, double tolerancia)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            if (fabs(M1[i][j] - M2[i][j]) > tolerancia)
            {
                return false;
            }
        }
    }
    return true;
}

bool verificarTodasMatricesIguales(
    const vector<vector<double>> &base,
    const vector<vector<double>> &transpuesta,
    const vector<vector<double>> &loopSwap,
    const vector<vector<double>> &paralela,
    const vector<vector<double>> &tiling,
    int N,
    double tolerancia)
{
    return matricesIguales(base, transpuesta, N, tolerancia) &&
           matricesIguales(base, loopSwap, N, tolerancia) &&
           matricesIguales(base, paralela, N, tolerancia) &&
           matricesIguales(base, tiling, N, tolerancia);
}

int main()
{
    int N = 4096;
    int seed = 42;

    // 1. Preparación Única
    vector<vector<double>> A(N, vector<double>(N));
    vector<vector<double>> B(N, vector<double>(N));
    vector<vector<double>> BT(N, vector<double>(N, 0.0));
    vector<vector<double>> CBase(N, vector<double>(N, 0.0));
    vector<vector<double>> CTrans(N, vector<double>(N, 0.0));
    vector<vector<double>> CSwap(N, vector<double>(N, 0.0));
    vector<vector<double>> CPara(N, vector<double>(N, 0.0));
    vector<vector<double>> CTile(N, vector<double>(N, 0.0));

    llenarMatriz(A, N, seed);
    llenarMatriz(B, N, seed + 1);
    matrizTranspuesta(B, BT, N);

    cout << "--- Comparativa de Rendimiento (" << N << "x" << N << ") ---" << endl;

    // --- BLOQUE 1: BASE ---
    auto inicio = high_resolution_clock::now();
    naiveMultiplication(A, B, CBase, N);
    auto fin = high_resolution_clock::now();
    duration<double> tBase = fin - inicio;
    cout << "1. Algoritmo Base:         " << tBase.count() << " s" << endl;

    // --- BLOQUE 2: TRANSPUESTA ---
    reiniciarMatriz(CTrans, N);
    inicio = high_resolution_clock::now();
    transpuestaMultiplication(A, BT, CTrans, N);
    fin = high_resolution_clock::now();
    duration<double> tTrans = fin - inicio;
    cout << "2. Con Transpuesta:       " << tTrans.count() << " s (Mejora: " << tBase.count() / tTrans.count() << "x)" << endl;

    // --- BLOQUE 3: LOOP SWAP ---
    reiniciarMatriz(CSwap, N);
    inicio = high_resolution_clock::now();
    loopSwapMultiplication(A, B, CSwap, N);
    fin = high_resolution_clock::now();
    duration<double> tSwap = fin - inicio;
    cout << "3. Loop Swap (i-k-j):      " << tSwap.count() << " s (Mejora: " << tBase.count() / tSwap.count() << "x)" << endl;

    // --- BLOQUE 4: PARALELO ---
    reiniciarMatriz(CPara, N);
    inicio = high_resolution_clock::now();
    loopSwapParallelMultiplication(A, B, CPara, N);
    fin = high_resolution_clock::now();
    duration<double> tPara = fin - inicio;
    cout << "4. Loop Swap Paralelo:     " << tPara.count() << " s (Mejora Total: " << tBase.count() / tPara.count() << "x)" << endl;

    // --- BLOQUE 5: TILING ---
    int tileSize = 32;
    reiniciarMatriz(CTile, N);
    inicio = high_resolution_clock::now();
    tilingMultiplication(A, B, CTile, N, tileSize);
    fin = high_resolution_clock::now();
    duration<double> tTile = fin - inicio;
    cout << "5. Tiling (bloque " << tileSize << "):    " << tTile.count() << " s (Mejora: " << tBase.count() / tTile.count() << "x)" << endl;

    // --- VERIFICACION DE RESULTADOS ---
    double tolerancia = 1e-9;
    bool resultadosIguales = verificarTodasMatricesIguales(CBase, CTrans, CSwap, CPara, CTile, N, tolerancia);

    cout << "\n--- Verificacion de Correctitud ---" << endl;
    cout << "Base vs Transpuesta: " << (matricesIguales(CBase, CTrans, N, tolerancia) ? "IGUALES" : "DISTINTAS") << endl;
    cout << "Base vs Loop Swap:   " << (matricesIguales(CBase, CSwap, N, tolerancia) ? "IGUALES" : "DISTINTAS") << endl;
    cout << "Base vs Paralela:    " << (matricesIguales(CBase, CPara, N, tolerancia) ? "IGUALES" : "DISTINTAS") << endl;
    cout << "Base vs Tiling:      " << (matricesIguales(CBase, CTile, N, tolerancia) ? "IGUALES" : "DISTINTAS") << endl;
    cout << "Resultado final:     " << (resultadosIguales ? "TODAS LAS MATRICES COINCIDEN" : "HAY DIFERENCIAS ENTRE RESULTADOS") << endl;

    return 0;
}